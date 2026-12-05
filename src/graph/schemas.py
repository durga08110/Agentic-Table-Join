"""Structured outputs for every LLM step.

FIELD ORDER IS PART OF THE DESIGN. The model generates fields top to bottom, so each schema lists the boolean
"reasoning" checks first, then the decision, then (at the very end) a one-line reason. Each decision is therefore
conditioned on checks the model has already committed to, which gives chain-of-thought behaviour in a fixed,
machine-readable, comparable-across-runs form.
"""
from typing import List, Literal

from pydantic import BaseModel, Field


# ---- Stage 2: cheap schema matching ---------------------------------------
class CheapPairPlan(BaseModel):
    col_a: str = Field(description="Column of Table 1, exact spelling")
    col_b: str = Field(description="Column of Table 2, exact spelling")
    dtypes_compatible: bool = Field(description="Could the two dtypes hold the same kind of value (numeric vs string counts as compatible)?")
    names_look_like_spelling_variants: bool = Field(description="Names differ mostly by abbreviation, separators, casing or small typos")
    names_share_words_or_substrings: bool = Field(description="Names share words or substrings, possibly reordered or with extra words")
    method: Literal["editDistanceMatch", "tokenNgramMatch"] = Field(
        description="editDistanceMatch if spelling variants; tokenNgramMatch if they share words/substrings"
    )


class CheapSchemaPlan(BaseModel):
    pairs: List[CheapPairPlan] = Field(description="Pairs worth checking by name. May be empty.")


# ---- Stage 3: embeddings for columns the cheap methods did not cover --------
class EmbeddingPairPlan(BaseModel):
    col_a: str = Field(description="Uncovered column of Table 1, exact spelling")
    col_b: str = Field(description="Uncovered column of Table 2, exact spelling")
    dtypes_compatible: bool
    names_differ_but_may_mean_the_same: bool = Field(description="Different words, possibly the same concept (zip / postal_code)")
    sample_values_look_like_same_domain: bool = Field(description="Frequent/random values look like they come from the same kind of data")


class EmbeddingPlan(BaseModel):
    pairs: List[EmbeddingPairPlan] = Field(description="Only pairs where BOTH columns are in the uncovered lists. May be empty.")


# ---- Stage 4: value matching method per candidate pair ----------------------
class ValuePairPlan(BaseModel):
    col_a: str
    col_b: str
    values_look_like_clean_ids_or_numbers: bool
    values_have_case_punctuation_or_whitespace_noise: bool
    values_look_like_free_text_or_names: bool
    method: Literal["exactValueMatch", "fuzzyValueOverlap"] = Field(
        description="exactValueMatch for clean IDs/numbers/codes; fuzzyValueOverlap for messy text"
    )


class ValuePlan(BaseModel):
    pairs: List[ValuePairPlan] = Field(description="Exactly one entry per candidate pair")


# ---- Stage 5: final verdict --------------------------------------------------
class PairVerdict(BaseModel):
    col_a: str
    col_b: str
    names_suggest_same_entity: bool
    sample_values_look_same_domain: bool
    value_overlap_supports_join: bool = Field(description="Overlap metrics are meaningful given the distinct counts")
    join_cardinality_is_sane: bool = Field(description="False for coincidental matches of low-cardinality categories or joins that would explode")
    is_joinable: bool = Field(description="True only if all four checks above are true")
    reason: str = Field(description="One line, max 25 words, citing the decisive numbers")


class FinalVerdicts(BaseModel):
    verdicts: List[PairVerdict] = Field(description="Exactly one verdict per candidate pair")


# ---- Column glossary (name -> one-line description; expands abbreviations) ----
class ColumnDescription(BaseModel):
    name: str = Field(description="Column name, exact spelling")
    description: str = Field(description="One short sentence: what the column measures, abbreviations expanded, unit if obvious")


class ColumnDescriptions(BaseModel):
    items: List[ColumnDescription] = Field(description="Exactly one entry per column listed")
