import operator
from typing import Annotated, Any, TypedDict


class GraphState(TypedDict, total=False):
    table1Path: str
    table2Path: str

    profile1: dict[str, Any]          # profile of table 1 (see tools/profiling.py)
    profile2: dict[str, Any]

    cheapPlan: list[dict]             # LLM-chosen (col_a, col_b, method) for the cheap matchers
    schemaResults: list[dict]         # every schema-matching result so far (cheap + embeddings)
    coverage: dict                    # output of checkCoverage()
    embeddingPlan: list[dict]         # LLM-chosen pairs for embeddings (empty if coverage was fine)
    candidates: list[dict]            # top-k schema candidates sent to value matching
    valuePlan: list[dict]
    valueResults: list[dict]
    finalMatches: list[dict]          # verdicts + evidence, best first
    artifacts: dict[str, str]         # paths of the PNG / JSON written by the report node

    warnings: Annotated[list[str], operator.add]   # appended to by every node
