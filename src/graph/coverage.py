"""Coverage check after the cheap schema matchers, and the follow-up prompt asking the LLM for embedding pairs."""
from src import config
from src.tools.profiling import profileForPrompt


def checkCoverage(profile1: dict, profile2: dict, schemaResults: list, threshold: float = None, target: float = None) -> dict:
    """A column is *covered* when at least one schema result involving it scores >= threshold.

    Coverage is measured on the table with fewer columns (a join can use at most that many of them);
    if both have the same width, the lower of the two is used. If it is below `target`, embeddings are requested for
    the columns that are still uncovered.
    """
    threshold = config.SCHEMA_SCORE_THRESHOLD if threshold is None else threshold
    target = config.COVERAGE_TARGET if target is None else target

    bestA, bestB = {}, {}
    for r in schemaResults:
        if r.get("error"):
            continue
        s = float(r["score"])
        bestA[r["col_a"]] = max(bestA.get(r["col_a"], 0.0), s)
        bestB[r["col_b"]] = max(bestB.get(r["col_b"], 0.0), s)

    colsA, colsB = list(profile1["columns"]), list(profile2["columns"])
    coveredA = [c for c in colsA if bestA.get(c, 0.0) >= threshold]
    coveredB = [c for c in colsB if bestB.get(c, 0.0) >= threshold]
    uncoveredA = [c for c in colsA if c not in coveredA]
    uncoveredB = [c for c in colsB if c not in coveredB]
    covA = len(coveredA) / len(colsA) if colsA else 1.0
    covB = len(coveredB) / len(colsB) if colsB else 1.0

    if len(colsA) < len(colsB):
        metric = covA
    elif len(colsB) < len(colsA):
        metric = covB
    else:
        metric = min(covA, covB)

    low = metric < target
    return {
        "threshold": threshold, "target": target,
        "coverage_table1": round(covA, 4), "coverage_table2": round(covB, 4), "coverage_metric": round(metric, 4),
        "covered_table1": coveredA, "covered_table2": coveredB,
        "uncovered_table1": uncoveredA, "uncovered_table2": uncoveredB,
        "coverage_is_low": low,
        "embeddings_needed": bool(low and uncoveredA and uncoveredB),
    }


SCHEMA_METHODS_FOR_CANDIDATES = ("editDistanceMatch", "tokenNgramMatch", "tokenSetMatch", "embeddingMatch", "nameEmbeddingMatch")


def embeddingTopKPairs(report: dict, profile1: dict, profile2: dict) -> list:
    """Code (not the LLM) proposes candidate pairs for EVERY Table-1 column against EVERY Table-2 column.

    Two channels, unioned: (1) the EMBED_TOP_K_PER_SOURCE most similar columns by embedding, (2) the
    NAME_TOP_K_PER_SOURCE most similar by name (word-level + character trigrams). Columns that already matched
    something are NOT skipped, because one column can map to several (residual_tumor -> residual_tumor AND
    residual_disease). All four schema scorers are then run on each chosen pair.
    """
    import numpy as np

    from src.graph.evidence import dtypesCompatible
    from src.tools import matching, minhash
    from src.tools.embeddings import generateEmbeddings, nameText, profileText

    colsA, colsB = list(profile1["columns"]), list(profile2["columns"])
    if not colsA or not colsB:
        return []
    ea = np.asarray(generateEmbeddings([profileText(profile1["columns"][c]) for c in colsA]))
    eb = np.asarray(generateEmbeddings([profileText(profile2["columns"][c]) for c in colsB]))
    with matching._embeddingLock:  # reuse these vectors in embeddingMatch instead of re-encoding every pair
        for c, v in zip(colsA, ea):
            matching._embeddingCache[(1, c)] = v
        for c, v in zip(colsB, eb):
            matching._embeddingCache[(2, c)] = v
    sims = ea @ eb.T  # embeddings are L2-normalised -> cosine
    # name-only embeddings: robust when value codings differ or a column is empty
    na = np.asarray(generateEmbeddings([nameText(c, matching._descriptions.get((1, c), '')) for c in colsA]))
    nb = np.asarray(generateEmbeddings([nameText(c, matching._descriptions.get((2, c), '')) for c in colsB]))
    with matching._embeddingLock:
        for c, v in zip(colsA, na):
            matching._embeddingCache[(1, c, "name")] = v
        for c, v in zip(colsB, nb):
            matching._embeddingCache[(2, c, "name")] = v
    nsims = na @ nb.T

    n = config.NGRAM_SIZE
    shA = {c: minhash.shingles(c, n) for c in colsA}
    shB = {c: minhash.shingles(c, n) for c in colsB}

    def trigram(a, b):
        u = len(shA[a] | shB[b])
        return len(shA[a] & shB[b]) / u if u else 0.0

    chosen = set()
    for i, a in enumerate(colsA):
        dA = profile1["columns"][a]["dtype"]
        compat = [j for j, b in enumerate(colsB) if dtypesCompatible(dA, profile2["columns"][b]["dtype"])]
        byEmb = sorted(compat, key=lambda j: (-sims[i, j], colsB[j]))
        for j in [j for j in byEmb if sims[i, j] >= config.EMBED_MIN_COSINE][: config.EMBED_TOP_K_PER_SOURCE]:
            chosen.add((a, colsB[j]))
        byNameEmb = sorted(compat, key=lambda j: (-nsims[i, j], colsB[j]))
        for j in [j for j in byNameEmb if nsims[i, j] >= config.NAME_EMBED_MIN_COSINE][: config.NAME_EMBED_TOP_K_PER_SOURCE]:
            chosen.add((a, colsB[j]))
        nameScore = {j: max(matching.tokenSetScore(a, colsB[j]), trigram(a, colsB[j])) for j in compat}
        byName = sorted(compat, key=lambda j: (-nameScore[j], colsB[j]))
        for j in [j for j in byName if nameScore[j] >= config.NAME_MIN_SCORE][: config.NAME_TOP_K_PER_SOURCE]:
            chosen.add((a, colsB[j]))

    pairs = [{"col_a": a, "col_b": b, "method": m} for a, b in sorted(chosen) for m in SCHEMA_METHODS_FOR_CANDIDATES]
    return pairs[: config.MAX_EMBED_PAIRS * len(SCHEMA_METHODS_FOR_CANDIDATES)]


def buildEmbeddingRequest(report: dict, profile1: dict, profile2: dict) -> str:
    """The new prompt sent to the same LLM: only the uncovered columns, with their profiles."""
    return (
        f"The cheap name-based matchers left some columns without a candidate (score < {report['threshold']}).\n"
        f"Coverage of the narrower table is {report['coverage_metric']:.0%} (target {report['target']:.0%}).\n"
        f"Choose pairs (one uncovered column from each table) that may be the same concept despite different names, "
        f"to be compared by embeddings. At most {config.MAX_EMBED_PAIRS} pairs.\n\n"
        f"## Uncovered columns - Table 1\n{profileForPrompt(profile1, only=set(report['uncovered_table1']))}\n\n"
        f"## Uncovered columns - Table 2\n{profileForPrompt(profile2, only=set(report['uncovered_table2']))}\n"
    )
