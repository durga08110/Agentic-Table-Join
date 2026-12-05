"""One short system prompt per stage. LangGraph enforces the ORDER of stages, so no prompt has to say
'first do X, then Y'. Tool arguments are not described here either: the allowed methods are enum values in the
output schema (schemas.py) and each tool carries its own docstring."""
import json

from src import config
from src.tools.profiling import profileForPrompt

BASE = """You are one step of a Table Join Agent that finds which columns of Table 1 can be joined with columns of Table 2.
A pipeline runs the stages in a fixed order; you only handle the stage described below.
Column profiles look like: name | dtype | null % | distinct count | most frequent values | seeded random values.
Rules:
- Use only the profiles and evidence given. Do not invent columns; copy column names exactly.
- Answer by filling the required schema. Fill the boolean checks honestly and in order BEFORE the decision field;
  the decision must follow from the booleans you just set.
- Be conservative: a pair you cannot justify from the evidence should not be proposed.
- One-to-many mappings are EXPECTED: a single Table 1 column may map to several Table 2 columns (e.g. an 'age'
  field can map to 'age_at_diagnosis', 'days_to_birth', and 'age_at_index'). Propose ALL plausible pairings for
  each Table 1 column; do not stop at the single best match."""

CHEAP = """STAGE: cheap schema matching by column NAME.
Propose (col_a from Table 1, col_b from Table 2) pairs worth testing, each with exactly one method:
- editDistanceMatch: names look like spelling, abbreviation or format variants (cust_id vs customer_id).
- tokenNgramMatch (MinHash + LSH): names share words or substrings, reordered or with extra words (violation_code vs code_of_violation).
Enumerate ALL plausible pairings for each Table 1 column — a single col_a may appear with multiple col_b values.
The same pair may appear twice with different methods. Skip pairs with incompatible dtypes."""

EMBED = """STAGE: embedding pairs for columns that name matching could not cover.
You only see the still-uncovered columns of each table. Pick pairs that could be the SAME CONCEPT under different
names, using dtype and sample values as evidence. Both columns of a pair must come from the uncovered lists."""

VALUE = """STAGE: choose a value-matching method for each candidate pair (one entry per pair, no extras).
- exactValueMatch: clean identifiers, integers, codes, normalized strings.
- fuzzyValueOverlap: free text, names, addresses, mixed case/punctuation/whitespace, zero-padded codes."""

VERDICT = f"""STAGE: final join verdict. For every candidate pair you get evidence computed by code
(schema score, value overlap metrics, distinct counts) plus both columns' sample values.
Fill in this order: names_suggest_same_entity, sample_values_look_same_domain, value_overlap_supports_join,
join_cardinality_is_sane, then is_joinable (true only if all four are true), then reason (one line, max 25 words, cite numbers).
Read containment in the right direction: containment_a_in_b is the share of Table 1's distinct values found in Table 2.
A small Table 1 domain (e.g. 12 countries) fully contained in a larger Table 2 column is EXPECTED for code/category
columns; a low jaccard or low containment_b_in_a is then NOT evidence against the pair.
numeric_score (0-1) says how well the two numeric value distributions line up after the best unit conversion, numeric_factor
(30.4375 = months to days, 365.25 = years to days, a negative factor = sign flip). A high numeric_score means the SAME QUANTITY in a
different unit or coding: judge names_suggest_same_entity from that too, not from the names alone. intersection is the number of
distinct values the two columns share.
Each pair has value_evidence: 'ok', 'sparse' (a column is almost all null), 'empty' (a column has no values) or 'error' (the value check failed technically).
If it is not 'ok', value overlap tells you NOTHING: do not count missing data as disagreement. Set
sample_values_look_same_domain, value_overlap_supports_join and join_cardinality_is_sane to true (not applicable),
judge names_suggest_same_entity from the names, dtypes and any values that exist, and start the reason with 'values unavailable'.
Overlap of low-cardinality categories (<= {config.LOW_CARDINALITY_MAX_DISTINCT} distinct values) or a tiny domain matching a
large one is weak evidence: set join_cardinality_is_sane accordingly."""

SYSTEM = {k: BASE + "\n\n" + v for k, v in {"cheap": CHEAP, "embed": EMBED, "value": VALUE, "verdict": VERDICT}.items()}


def cheapRequest(p1: dict, p2: dict) -> str:
    return (f"## Table 1 profile ({p1['n_cols']} columns, {p1['n_rows']} rows)\n{profileForPrompt(p1)}\n\n"
            f"## Table 2 profile ({p2['n_cols']} columns, {p2['n_rows']} rows)\n{profileForPrompt(p2)}\n")


def _pairProfiles(items: list, p1: dict, p2: dict) -> str:
    colsA = {i["col_a"] for i in items}
    colsB = {i["col_b"] for i in items}
    return (f"## Table 1 columns involved\n{profileForPrompt(p1, only=colsA)}\n\n"
            f"## Table 2 columns involved\n{profileForPrompt(p2, only=colsB)}\n")


def valueRequest(candidates: list, p1: dict, p2: dict) -> str:
    lines = [f"PAIR {json.dumps({'col_a': c['col_a'], 'col_b': c['col_b'], 'schema_score': c['schema_score']}, ensure_ascii=False)}"
             for c in candidates]
    return "## Candidate pairs (one value method each)\n" + "\n".join(lines) + "\n\n" + _pairProfiles(candidates, p1, p2)


_EVIDENCE_KEYS = ["col_a", "col_b", "dtype_a", "dtype_b", "schema_score", "schema_methods", "value_method", "value_score",
                  "value_evidence", "numeric_score", "numeric_factor", "intersection", "nonnull_a", "nonnull_b", "jaccard", "containment_a_in_b", "containment_b_in_a", "distinct_a", "distinct_b",
                  "low_cardinality_pair", "tiny_domain_one_side", "key_like_a", "key_like_b"]


def verdictRequest(evidence: list, p1: dict, p2: dict) -> str:
    lines = [f"PAIR {json.dumps({k: e[k] for k in _EVIDENCE_KEYS}, ensure_ascii=False)}" for e in evidence]
    return "## Evidence per candidate pair (one verdict each)\n" + "\n".join(lines) + "\n\n" + _pairProfiles(evidence, p1, p2)


SYSTEM["describe"] = (
    "You are a data dictionary writer for biomedical tabular data (clinical, genomic, cancer-registry columns). For every "
    "column listed write ONE short sentence saying what it measures. Expand abbreviations (pT = pathologic primary tumor stage, "
    "pN = regional lymph nodes, pM = distant metastasis, BMI, ECOG ...), name the unit when it is obvious, and use the sample "
    "values only as hints. Do not invent details that the name and samples do not support. Return exactly one entry per column."
)


def describeRequest(names: list, profile: dict) -> str:
    lines = []
    for n in names:
        c = profile["columns"][n]
        samples = ", ".join(str(t["value"])[:25] for t in c["top_values"][:3])
        lines.append(f"- {n} | {c['dtype']} | e.g. {samples}")
    return "## Columns\n" + "\n".join(lines)
