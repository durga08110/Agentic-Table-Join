"""Deterministic (non-LLM) logic: dtype compatibility, evidence booleans, and the final decision rule."""
from src import config

JUDGMENT_FIELDS = [
    "names_suggest_same_entity",
    "sample_values_look_same_domain",
    "value_overlap_supports_join",
    "join_cardinality_is_sane",
]

_NUMERIC = {"tinyint", "smallint", "int", "bigint", "float", "double"}


def dtypeGroup(dtype: str) -> str:
    t = dtype.lower()
    if t in _NUMERIC or t.startswith("decimal"):
        return "numeric"
    if t == "string":
        return "string"
    if t == "boolean":
        return "boolean"
    if t == "date":
        return "date"
    if t.startswith("timestamp"):
        return "timestamp"
    return "other"


def dtypesCompatible(dtypeA: str, dtypeB: str) -> bool:
    ga, gb = dtypeGroup(dtypeA), dtypeGroup(dtypeB)
    if ga == gb:
        return True
    return {ga, gb} in ({"numeric", "string"}, {"date", "string"}, {"timestamp", "string"}, {"date", "timestamp"})


def valueEvidenceStatus(colA: dict, colB: dict, nA: int, nB: int) -> str:
    """'empty' = a side has no values, 'sparse' = a side is almost all null, else 'ok'.

    Overlap computed on a handful of stray values (e.g. 1 non-null row out of 300) is not evidence either way:
    containment of one value inside the other column's domain is trivially 1.0.
    """
    if nA == 0 or nB == 0:
        return "empty"
    for col in (colA, colB):
        nonNull = col.get("n_nonnull")
        if nonNull is None:
            nonNull = round((1.0 - col.get("null_pct", 0.0)) * max(col.get("n_distinct", 0), 1))
        frac = 1.0 - col.get("null_pct", 0.0)
        if nonNull < config.MIN_NONNULL_ROWS or (config.MIN_NONNULL_FRACTION and frac < config.MIN_NONNULL_FRACTION):
            return "sparse"
    return "ok"


def buildEvidence(candidate: dict, value: dict, colA: dict, colB: dict) -> dict:
    """Every number/boolean here is computed by code from tool output, never by the LLM."""
    value = value or {}
    rawValueScore = float(value.get("score", 0.0) or 0.0)
    nA, nB = value.get("distinct_a", colA["n_distinct"]), value.get("distinct_b", colB["n_distinct"])
    valueEvidence = "error" if value.get("error") else valueEvidenceStatus(colA, colB, nA, nB)
    valueScore = rawValueScore if valueEvidence == "ok" else 0.0  # no usable evidence -> no score (never 1.0 from 1 stray value)
    low = config.LOW_CARDINALITY_MAX_DISTINCT
    return {
        "col_a": candidate["col_a"], "col_b": candidate["col_b"],
        "dtype_a": colA["dtype"], "dtype_b": colB["dtype"],
        "dtype_compatible": dtypesCompatible(colA["dtype"], colB["dtype"]),
        "schema_score": candidate["schema_score"],
        "schema_methods": candidate["schema_methods"],
        "schema_score_high": candidate["schema_score"] >= config.SCHEMA_SCORE_THRESHOLD,
        "value_method": value.get("method"),
        "value_score": valueScore,
        "raw_value_score": rawValueScore,
        "value_evidence": valueEvidence,
        "null_pct_a": colA.get("null_pct"), "null_pct_b": colB.get("null_pct"),
        "nonnull_a": colA.get("n_nonnull"), "nonnull_b": colB.get("n_nonnull"),
        "numeric_score": float(value.get("numeric_score", 0.0) or 0.0),
        "numeric_factor": value.get("numeric_factor"),
        "intersection": int(value.get("intersection", 0) or 0),
        "jaccard": value.get("jaccard", 0.0),
        "containment_a_in_b": value.get("containment_a_in_b", 0.0),
        "containment_b_in_a": value.get("containment_b_in_a", 0.0),
        "distinct_a": nA, "distinct_b": nB,
        "value_overlap_high": valueScore >= config.VALUE_SCORE_THRESHOLD,
        "low_cardinality_pair": max(nA, nB) <= low,
        "tiny_domain_one_side": min(nA, nB) <= low,
        "key_like_a": colA["distinct_ratio"] >= config.KEY_LIKE_DISTINCT_RATIO,
        "key_like_b": colB["distinct_ratio"] >= config.KEY_LIKE_DISTINCT_RATIO,
        "value_error": value.get("error"),
    }


def finalizeMatch(evidence: dict, verdict) -> dict:
    """Combine the LLM's boolean judgments with hard code gates. The decision is a pure function of booleans.

    Two outcomes are possible when the values CAN be compared (value_evidence == 'ok'):
      JOIN     = all four judgment booleans AND all gates
      no       = otherwise
    When a column is empty/sparse, value overlap says nothing, so it is NOT used as evidence against the pair:
      MAP_ONLY = names/dtype say it is the same field, but the data cannot confirm a join (is_joinable stays False)
      no       = names/dtype do not support it either
    The LLM's own `is_joinable` is kept as `llm_is_joinable`; disagreements are flagged.
    """
    if verdict is not None:
        judgments = {f: bool(getattr(verdict, f)) for f in JUDGMENT_FIELDS}
        llmJoinable, reason, judgedBy = bool(verdict.is_joinable), verdict.reason, "llm"
    else:  # LLM skipped this pair -> deterministic fallback from the evidence
        judgments = {
            "names_suggest_same_entity": evidence["schema_score_high"],
            "sample_values_look_same_domain": evidence["value_overlap_high"],
            "value_overlap_supports_join": evidence["value_overlap_high"],
            "join_cardinality_is_sane": not evidence["low_cardinality_pair"],
        }
        llmJoinable, reason, judgedBy = None, "No LLM verdict for this pair; decided by rules from the evidence.", "rules"

    # Strong value / unit evidence overrides a "names differ" judgment (Ethnicity vs race share their values;
    # Age.in.Month vs age_at_diagnosis is the same quantity in other units). It can only lift a pair to MAP_ONLY,
    # never to JOIN, and only if the pair already passed the schema threshold.
    if (verdict is not None and not judgments["names_suggest_same_entity"] and evidence["dtype_compatible"]
            and evidence["schema_score"] >= config.MAP_ONLY_MIN_SCHEMA):
        why = None
        if evidence["numeric_score"] >= config.NUMERIC_MATCH_MIN:
            why = f"same quantity after unit factor {evidence['numeric_factor']:g}"
        elif (evidence["value_evidence"] == "ok" and evidence["value_score"] >= config.VALUE_OVERRIDE_MIN
              and evidence["intersection"] >= config.VALUE_OVERRIDE_MIN_INTERSECTION):
            why = f"{evidence['intersection']} shared values, overlap {evidence['value_score']:.2f}"
        if why:
            judgments["names_suggest_same_entity"] = True
            reason = f"[{why} overrides names] {reason}"

    valueUsable = evidence["value_evidence"] == "ok"
    if valueUsable:
        gates = {
            "dtype_compatible": evidence["dtype_compatible"],
            "value_score_above_floor": evidence["value_score"] >= config.VALUE_SCORE_FLOOR,
            "not_low_cardinality_coincidence": not (evidence["low_cardinality_pair"] and not evidence["schema_score_high"]),
            "value_check_succeeded": evidence["value_error"] is None,
        }
        isJoinable = all(judgments.values()) and all(gates.values())
        status = "JOIN" if isJoinable else "no"
        # Same field, different coding (e.g. paper vs GDC vocabularies): a strong name match must not be vetoed by
        # low value overlap alone. It is reported as MAP_ONLY, never as a join.
        if (not isJoinable and judgments["names_suggest_same_entity"] and evidence["dtype_compatible"]
                and evidence["value_error"] is None and evidence["schema_score"] >= config.MAP_ONLY_MIN_SCHEMA):
            status = "MAP_ONLY"
            reason = f"[values differ, strong name match] {reason}"
        finalScore = config.SCORE_WEIGHT_SCHEMA * evidence["schema_score"] + config.SCORE_WEIGHT_VALUE * evidence["value_score"]
    else:
        # value-based judgments/gates are not applicable; decide on the name + dtype evidence only
        gates = {
            "dtype_compatible": evidence["dtype_compatible"],
            "schema_score_high": evidence["schema_score_high"],
            # with no usable values the name is the ONLY evidence, so demand a strong one
            "schema_score_strong": evidence["schema_score"] >= config.MAP_ONLY_MIN_SCHEMA,
        }
        isMapOnly = judgments["names_suggest_same_entity"] and all(gates.values())
        isJoinable = False
        status = "MAP_ONLY" if isMapOnly else "no"
        finalScore = evidence["schema_score"]  # do not punish a good name match for missing data
        why = "value check failed" if evidence["value_evidence"] == "error" else f"{evidence['value_evidence']} column, values not comparable"
        reason = f"[{why}] {reason}"
    isMapping = status in ("JOIN", "MAP_ONLY")
    llmAgrees = llmJoinable is None or llmJoinable == isJoinable or (llmJoinable and isMapping)
    return {
        **evidence,
        **judgments,
        "gates": gates,
        "is_joinable": isJoinable,
        "is_mapping": isMapping,
        "status": status,
        "llm_is_joinable": llmJoinable,
        "decision_overridden": not llmAgrees,
        "judged_by": judgedBy,
        "reason": reason,
        "final_score": round(finalScore, 4),
    }
