"""LangGraph pipeline. The graph (not the LLM) owns the order of the stages:

 profile -> cheap_plan -> cheap_exec -> coverage --(low)--> embed_exec -> select
                                           \\----(ok)--------------------> select
 select -> value_plan -> value_exec -> verdict -> report

LLM steps return Pydantic objects (schemas.py) whose boolean checks come before the decision; the chosen pairs are then
executed by the real LangChain tools in parallel. Everything numeric (coverage, top-k, gates, final decision) is code.
"""
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from src import config
from src.graph import prompts
from src.graph.coverage import checkCoverage, embeddingTopKPairs
from src.graph.evidence import buildEvidence, dtypesCompatible, finalizeMatch
from src.graph.schemas import CheapSchemaPlan, EmbeddingPlan, FinalVerdicts, ValuePlan
from src.graph.state import GraphState
from src.tools import registry
from src.tools.cache import loadJson, saveJson, sha
from src.tools import matching
from src.tools.matching import SCHEMA_TOOLS, VALUE_TOOLS, cleanupSpark, numericRangeScores, prefetchDistinct
from src.tools.profiling import getProfile
from src.viz.plots import formatTable, renderReport

# ----------------------------------------------------------------------------- LLM access
_llm = None


def setLlm(llm) -> None:
    """Inject any chat model that supports .with_structured_output() (used by the tests)."""
    global _llm
    _llm = llm


def getLlm():
    global _llm
    if _llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI  # reads GOOGLE_API_KEY from the environment

        _llm = ChatGoogleGenerativeAI(model=config.MODEL_NAME, temperature=config.TEMPERATURE)
    return _llm


def structuredCall(stage: str, schema, human: str):
    """One LLM call -> validated Pydantic object. Identical prompts replay the cached decision (reproducibility)."""
    system = prompts.SYSTEM[stage]
    key = sha("decision-v1", stage, config.MODEL_NAME, schema.__name__, system, human)
    if config.USE_DECISION_CACHE:
        hit = loadJson("decisions", key)
        if hit is not None:
            return schema.model_validate(hit)

    runnable = getLlm().with_structured_output(schema)
    lastError = None
    for _ in range(3):
        try:
            out = runnable.invoke([SystemMessage(content=system), HumanMessage(content=human)])
            result = out if isinstance(out, schema) else schema.model_validate(out)
            break
        except Exception as e:  # malformed / empty structured output -> retry
            lastError = e
    else:
        raise RuntimeError(f"LLM stage '{stage}' failed after 3 attempts: {lastError}") from lastError

    if config.USE_DECISION_CACHE:
        saveJson("decisions", key, result.model_dump())
    return result


# ----------------------------------------------------------------------------- helpers
def _dtypes(profile):
    return {c: v["dtype"] for c, v in profile["columns"].items()}


def _sanitize(pairs, p1, p2, defaultMethod=None, allowedA=None, allowedB=None):
    """Drop hallucinated columns, out-of-scope pairs, dtype-incompatible pairs and duplicates (deterministic guard)."""
    dA, dB = _dtypes(p1), _dtypes(p2)
    kept, warns, seen = [], [], set()
    for p in pairs:
        d = p.model_dump()
        method = d.get("method", defaultMethod)
        if d["col_a"] not in dA or d["col_b"] not in dB:
            warns.append(f"dropped pair with unknown column: {d['col_a']!r} / {d['col_b']!r}")
        elif (allowedA is not None and d["col_a"] not in allowedA) or (allowedB is not None and d["col_b"] not in allowedB):
            warns.append(f"dropped pair outside the allowed (uncovered) columns: {d['col_a']!r} / {d['col_b']!r}")
        elif not dtypesCompatible(dA[d["col_a"]], dB[d["col_b"]]):
            warns.append(f"dropped dtype-incompatible pair: {d['col_a']} ({dA[d['col_a']]}) / {d['col_b']} ({dB[d['col_b']]})")
        elif (d["col_a"], d["col_b"], method) not in seen:
            seen.add((d["col_a"], d["col_b"], method))
            kept.append({**d, "method": method})
    return kept, warns


def runTools(items, toolMap):
    """Run (col_a, col_b, method) items in parallel with the real LangChain tools. Order and results are deterministic."""
    def one(item):
        try:
            out = toolMap[item["method"]].invoke({"col_a": item["col_a"], "col_b": item["col_b"]})
            return {**item, **out, "error": None}
        except Exception as e:  # one bad pair must not kill the run
            return {**item, "score": 0.0, "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        results = list(pool.map(one, items))
    warns = [f"{r['method']}({r['col_a']}, {r['col_b']}) failed: {r['error']}" for r in results if r["error"]]
    return results, warns


def _chunks(items):
    n = max(config.LLM_BATCH_PAIRS, 1)
    return [items[i:i + n] for i in range(0, len(items), n)]


# ----------------------------------------------------------------------------- nodes
def profileNode(state: GraphState):
    p1 = getProfile(state["table1Path"], "Table 1")
    p2 = getProfile(state["table2Path"], "Table 2")
    registry.setContext(state["table1Path"], state["table2Path"], p1, p2)
    return {"profile1": p1, "profile2": p2}


def cheapPlanNode(state: GraphState):
    p1, p2 = state["profile1"], state["profile2"]
    plan = structuredCall("cheap", CheapSchemaPlan, prompts.cheapRequest(p1, p2))
    pairs, warns = _sanitize(plan.pairs, p1, p2)
    return {"cheapPlan": pairs, "warnings": warns}


def cheapExecNode(state: GraphState):
    results, warns = runTools(state["cheapPlan"], SCHEMA_TOOLS)
    return {"schemaResults": results, "warnings": warns}


def _describeColumns(p1, p2) -> list:
    """Column glossary: one cached LLM call per DESC_BATCH columns (or a user-supplied dictionary per table).
    Expands abbreviations (pT, pN, cm ...) so the name-embedding channel can match names that share no words."""
    import json as _json

    from src.graph.schemas import ColumnDescriptions

    warns = []
    for table, profile, path in ((1, p1, config.DESCRIPTIONS_JSON_1), (2, p2, config.DESCRIPTIONS_JSON_2)):
        names = list(profile["columns"])
        given = {}
        if path:
            try:
                given = {k: str(v) for k, v in _json.load(open(path, encoding="utf-8")).items()}
            except Exception as e:
                warns.append(f"could not read descriptions file {path}: {e}")
        for n in names:
            if n in given:
                matching._descriptions[(table, n)] = given[n]
        todo = [n for n in names if n not in given]
        if not config.USE_COLUMN_DESCRIPTIONS:
            continue
        for i in range(0, len(todo), max(config.DESC_BATCH, 1)):
            chunk = todo[i:i + config.DESC_BATCH]
            try:
                out = structuredCall("describe", ColumnDescriptions, prompts.describeRequest(chunk, profile))
            except Exception as e:  # descriptions are an enhancement, never a reason to fail the run
                warns.append(f"column descriptions failed for table {table} ({e}); continuing without them")
                continue
            for it in out.items:
                if it.name in profile["columns"]:
                    matching._descriptions[(table, it.name)] = it.description
    return warns


def coverageNode(state: GraphState):
    """Check coverage of the cheap results; if low, send a NEW prompt asking the LLM which uncovered columns to embed."""
    p1, p2 = state["profile1"], state["profile2"]
    report = checkCoverage(p1, p2, state.get("schemaResults", []))
    # Candidate generation is exhaustive and cheap, so it always runs: coverage only measures the LLM name plan,
    # and a covered column can still have further matches (one-to-many).
    warns = _describeColumns(p1, p2)
    pairs = embeddingTopKPairs(report, p1, p2)
    return {"coverage": report, "embeddingPlan": pairs, "warnings": warns}


def routeAfterCoverage(state: GraphState) -> str:
    return "embed_exec" if state.get("embeddingPlan") else "select"


def embedExecNode(state: GraphState):
    results, warns = runTools(state["embeddingPlan"], SCHEMA_TOOLS)
    return {"schemaResults": state.get("schemaResults", []) + results, "warnings": warns}


def selectNode(state: GraphState):
    """Merge all schema results per (col_a, col_b), keep the top-k per source column then apply a global cap.

    One-to-many is explicitly supported: a single Table-1 column can match multiple Table-2 columns.
    Within each col_a bucket, results are sorted by schema_score descending and the top
    config.TOP_K_PER_SOURCE are kept. The union of those buckets is then sorted globally and capped at
    config.TOP_K_CANDIDATES before being sent to value matching.
    """
    merged = {}
    for r in state.get("schemaResults", []):
        if r.get("error"):
            continue
        m = merged.setdefault((r["col_a"], r["col_b"]), {"col_a": r["col_a"], "col_b": r["col_b"], "schema_methods": {}})
        m["schema_methods"][r["method"]] = r["score"]
    cands = []
    for m in merged.values():
        m["schema_score"] = max(m["schema_methods"].values())
        cands.append(m)
    cands.sort(key=lambda c: (-c["schema_score"], c["col_a"], c["col_b"]))

    # Per-source cap: keep up to TOP_K_PER_SOURCE Table-2 matches for each Table-1 column.
    per_source: dict[str, list] = {}
    for c in cands:
        per_source.setdefault(c["col_a"], []).append(c)
    per_source_capped = []
    for col_a_cands in per_source.values():
        # already sorted by score descending; apply threshold then cap
        qualifying = [c for c in col_a_cands if c["schema_score"] >= config.SCHEMA_SCORE_THRESHOLD]
        per_source_capped.extend(qualifying[: config.TOP_K_PER_SOURCE])

    # Re-sort globally and apply the overall cap
    per_source_capped.sort(key=lambda c: (-c["schema_score"], c["col_a"], c["col_b"]))
    chosen = per_source_capped[: config.TOP_K_CANDIDATES]

    warns = []
    if not chosen:
        # Fallback: nothing reached the threshold — take the best few regardless of score
        fallback = []
        for col_a_cands in per_source.values():
            positive = [c for c in col_a_cands if c["schema_score"] > 0]
            fallback.extend(positive[: config.TOP_K_PER_SOURCE])
        fallback.sort(key=lambda c: (-c["schema_score"], c["col_a"], c["col_b"]))
        chosen = fallback[: config.FALLBACK_CANDIDATES]
        if chosen:
            warns.append(f"no pair reached schema score {config.SCHEMA_SCORE_THRESHOLD}; value-checking the best {len(chosen)} anyway")
    return {"candidates": chosen, "warnings": warns}


def valuePlanNode(state: GraphState):
    cands, p1, p2 = state["candidates"], state["profile1"], state["profile2"]
    if not cands:
        return {"valuePlan": []}
    byPair = {}
    for chunk in _chunks(cands):
        plan = structuredCall("value", ValuePlan, prompts.valueRequest(chunk, p1, p2))
        for p in plan.pairs:
            byPair.setdefault((p.col_a, p.col_b), p.method)
    chosen, warns = [], []
    for c in cands:
        method = byPair.get((c["col_a"], c["col_b"]))
        if method is None:  # LLM skipped this candidate -> deterministic default
            numeric = p1["columns"][c["col_a"]]["dtype"] != "string" and p2["columns"][c["col_b"]]["dtype"] != "string"
            method = "exactValueMatch" if numeric else "fuzzyValueOverlap"
            warns.append(f"no value method chosen for {c['col_a']} / {c['col_b']}; defaulted to {method}")
        chosen.append({"col_a": c["col_a"], "col_b": c["col_b"], "method": method})
    return {"valuePlan": chosen, "warnings": warns}


def valueExecNode(state: GraphState):
    prefetchDistinct(state["valuePlan"])  # one Spark job per table instead of several per pair
    results, warns = runTools(state["valuePlan"], VALUE_TOOLS)
    numeric = numericRangeScores(state["valuePlan"])  # unit-aware numeric check, same prefetched values
    for r in results:
        r.update(numeric.get((r["col_a"], r["col_b"]), {}))
    return {"valueResults": results, "warnings": warns}


def verdictNode(state: GraphState):
    cands, p1, p2 = state["candidates"], state["profile1"], state["profile2"]
    if not cands:
        return {"finalMatches": []}
    valueBy = {(r["col_a"], r["col_b"]): r for r in state.get("valueResults", [])}
    evidence = [buildEvidence(c, valueBy.get((c["col_a"], c["col_b"])), p1["columns"][c["col_a"]], p2["columns"][c["col_b"]])
                for c in cands]
    verdictBy = {}
    for chunk in _chunks(evidence):
        resp = structuredCall("verdict", FinalVerdicts, prompts.verdictRequest(chunk, p1, p2))
        verdictBy.update({(v.col_a, v.col_b): v for v in resp.verdicts})
    matches = [finalizeMatch(e, verdictBy.get((e["col_a"], e["col_b"]))) for e in evidence]
    order = {"JOIN": 0, "MAP_ONLY": 1, "no": 2}
    matches.sort(key=lambda m: (order[m["status"]], -m["final_score"], m["col_a"], m["col_b"]))
    return {"finalMatches": matches}


def reportNode(state: GraphState):
    artifacts = renderReport(state, config.OUTPUT_DIR)
    print("\n" + formatTable(state.get("finalMatches", [])))
    failed = [m for m in state.get("finalMatches", []) if m.get("value_error")]
    if failed:
        print(f"\n!! {len(failed)} value check(s) FAILED (Spark/JVM problem, not a data problem); those pairs were judged on names only. "
              f"See 'value_error' in the JSON; re-run to retry them.")
    print(f"\nSaved: {artifacts['image'] or '(plot off: set PLOT_ENABLED=1)'}  |  {artifacts['json']}")
    cleanupSpark()
    return {"artifacts": artifacts}


# ----------------------------------------------------------------------------- graph
def buildGraph():
    g = StateGraph(GraphState)
    g.add_node("profile", profileNode)
    g.add_node("cheap_plan", cheapPlanNode)
    g.add_node("cheap_exec", cheapExecNode)
    g.add_node("coverage", coverageNode)
    g.add_node("embed_exec", embedExecNode)
    g.add_node("select", selectNode)
    g.add_node("value_plan", valuePlanNode)
    g.add_node("value_exec", valueExecNode)
    g.add_node("verdict", verdictNode)
    g.add_node("report", reportNode)

    g.add_edge(START, "profile")
    g.add_edge("profile", "cheap_plan")
    g.add_edge("cheap_plan", "cheap_exec")
    g.add_edge("cheap_exec", "coverage")
    g.add_conditional_edges("coverage", routeAfterCoverage, {"embed_exec": "embed_exec", "select": "select"})
    g.add_edge("embed_exec", "select")
    g.add_edge("select", "value_plan")
    g.add_edge("value_plan", "value_exec")
    g.add_edge("value_exec", "verdict")
    g.add_edge("verdict", "report")
    g.add_edge("report", END)
    return g.compile()
