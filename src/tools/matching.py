"""All matching methods as LangChain tools. Every tool takes exactly two strings:
col_a = a column of Table 1, col_b = a column of Table 2 (paths and profiles come from registry.ctx).
Every tool returns a dict with a numeric "score" in [0, 1] plus method-specific details.
"""
import re
import threading

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from py4j.protocol import Py4JError, Py4JJavaError
from pyspark import StorageLevel
from pyspark.sql import functions as F

from src import config
from src.tools import minhash
from src.tools.embeddings import generateEmbeddings, profileText, nameText
from src.tools.registry import ctx
from src.tools.sparkSession import getSparkSession, resetSparkSession


class PairArgs(BaseModel):
    col_a: str = Field(description="Column name from Table 1, spelled exactly as in its profile")
    col_b: str = Field(description="Column name from Table 2, spelled exactly as in its profile")


# --------------------------------------------------------------------------- schema matching
def cosineSimilarity(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm else 0.0


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@tool(args_schema=PairArgs)
def editDistanceMatch(col_a: str, col_b: str) -> dict:
    """Schema matching (cheap): normalized edit-distance similarity between two column NAMES.
    Use when the names look like spelling, abbreviation or format variants (cust_id vs customer_id)."""
    ctx.column(1, col_a), ctx.column(2, col_b)  # validates both names exist
    a, b = minhash.normalizeName(col_a), minhash.normalizeName(col_b)
    longest = max(len(a), len(b))
    score = 1.0 if longest == 0 else 1.0 - _levenshtein(a, b) / longest
    return {"score": round(score, 4), "method": "editDistanceMatch"}


@tool(args_schema=PairArgs)
def tokenNgramMatch(col_a: str, col_b: str) -> dict:
    """Schema matching (cheap): MinHash estimate of the Jaccard similarity of the character n-grams of two column
    NAMES, plus whether LSH banding would put them in the same bucket. Use when names share words or substrings
    but differ in order, prefix/suffix or extra words (violation_code vs code_of_violation)."""
    ctx.column(1, col_a), ctx.column(2, col_b)
    n = config.NGRAM_SIZE
    sa, sb = minhash.shingles(col_a, n), minhash.shingles(col_b, n)
    hasher = minhash.getHasher()
    sigA, sigB = hasher.signature(sa), hasher.signature(sb)
    return {
        "score": round(minhash.estimateJaccard(sigA, sigB), 4),
        "lsh_collision": minhash.lshCollision(sigA, sigB, config.LSH_BANDS),
        "n_shingles": [len(sa), len(sb)],
        "method": "tokenNgramMatch",
    }


_STOPWORDS = {"of", "at", "to", "the", "is", "this", "for", "in", "and", "by", "with", "a"}


def nameTokens(name: str) -> set:
    parts = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    return {t for t in re.split(r"[^a-z0-9]+", parts.lower()) if t and t not in _STOPWORDS}


def tokenSetScore(a: str, b: str) -> float:
    """Word-level similarity of two column names, order-insensitive (follow_up_days == days_to_follow_up = 1.0).
    A name whose words are ALL contained in the other's (age vs age_at_diagnosis) scores 0.6-1.0 by relative length."""
    ta, tb = nameTokens(a), nameTokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    score = inter / len(ta | tb)
    small, large = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if inter == len(small):
        score = max(score, 0.6 + 0.4 * len(small) / len(large))
    return score


@tool(args_schema=PairArgs)
def tokenSetMatch(col_a: str, col_b: str) -> dict:
    """Schema matching (cheap): word-level overlap of two column NAMES, ignoring word order and filler words
    (follow_up_days vs days_to_follow_up; age vs age_at_diagnosis)."""
    ctx.column(1, col_a), ctx.column(2, col_b)
    return {"score": round(tokenSetScore(col_a, col_b), 4), "method": "tokenSetMatch"}


_embeddingCache = {}
_embeddingLock = threading.Lock()


def _columnEmbedding(table: int, col: str) -> np.ndarray:
    key = (table, col)
    with _embeddingLock:
        if key not in _embeddingCache:
            _embeddingCache[key] = generateEmbeddings([profileText(ctx.column(table, col))])[0]
        return _embeddingCache[key]


_descriptions = {}  # (table, col) -> one-line description (LLM glossary or user-supplied dictionary)


def _nameEmbedding(table: int, col: str) -> np.ndarray:
    key = (table, col, "name")
    with _embeddingLock:
        if key not in _embeddingCache:
            _embeddingCache[key] = generateEmbeddings([nameText(col, _descriptions.get((table, col), ""))])[0]
        return _embeddingCache[key]


@tool(args_schema=PairArgs)
def nameEmbeddingMatch(col_a: str, col_b: str) -> dict:
    """Schema matching: cosine similarity of sentence embeddings of the column NAMES only (no values). Finds
    synonyms and abbreviations when value codings differ or a column is empty (sex vs gender, pT vs ajcc_pathologic_t)."""
    ctx.column(1, col_a), ctx.column(2, col_b)
    score = cosineSimilarity(_nameEmbedding(1, col_a), _nameEmbedding(2, col_b))
    return {"score": round(max(score, 0.0), 4), "method": "nameEmbeddingMatch"}


@tool(args_schema=PairArgs)
def embeddingMatch(col_a: str, col_b: str) -> dict:
    """Schema matching (costlier): cosine similarity of sentence embeddings built from each column's name, dtype and
    sample values. Use when names differ but the columns may mean the same thing (zip vs postal_code)."""
    score = cosineSimilarity(_columnEmbedding(1, col_a), _columnEmbedding(2, col_b))
    return {"score": round(max(score, 0.0), 4), "method": "embeddingMatch"}


# --------------------------------------------------------------------------- value matching
# Strategy: values of the columns that are actually compared are fetched ONCE per table (prefetchDistinct, a single
# Spark job) and overlaps are computed on the driver. Columns beyond LOCAL_DISTINCT_BUDGET use the
# per-pair Spark join. Every Spark call is serialized and, if the JVM/gateway died, retried once on a fresh session.
_tables, _distinct, _local, _localNorm = {}, {}, {}, {}
_sparkLock = threading.RLock()


def _q(col: str) -> str:
    return "`" + col.replace("`", "``") + "`"


def _lit(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\\'")


def _isJvmError(e: Exception) -> bool:
    text = f"{type(e).__name__} {e}"
    return (isinstance(e, (Py4JError, ConnectionError)) and not isinstance(e, Py4JJavaError)) or \
        "does not exist in the JVM" in text or "Connection refused" in text or "Answer from Java side is empty" in text


def _resetSpark() -> None:
    with _sparkLock:
        _tables.clear()
        _distinct.clear()  # cached DataFrames belong to the dead session
        resetSparkSession()


def _sparkRetry(fn):
    """Run fn under the Spark lock; if the JVM/gateway is dead, rebuild the session and retry once."""
    with _sparkLock:
        try:
            return fn()
        except Exception as e:
            if not _isJvmError(e):
                raise
            _resetSpark()
            return fn()


def _tableDf(table: int):
    with _sparkLock:
        if table not in _tables:
            _tables[table] = getSparkSession().read.csv(ctx.path(table), header=True, inferSchema=True)
        return _tables[table]


def _streamDistinct(table: int, cols: list, sets: dict) -> None:
    """Add the distinct non-empty values of `cols` to `sets`, streamed one partition at a time (never one big collect())."""
    stackArgs = ", ".join(f"'{_lit(c)}', CAST({_q(c)} AS STRING)" for c in cols)
    melted = _tableDf(table).select(F.expr(f"stack({len(cols)}, {stackArgs}) AS (col_name, val)"))
    for r in melted.where(F.col("val").isNotNull() & (F.col("val") != "")).distinct().toLocalIterator():
        sets[r["col_name"]].add(r["val"])


def prefetchDistinct(items: list) -> None:
    """Pull the distinct values of the compared columns to the driver, up to LOCAL_DISTINCT_BUDGET values in total
    (smallest columns first). Every other column is compared in Spark, so driver memory stays bounded."""
    want = {}
    for it in items:
        for table, col in ((1, it["col_a"]), (2, it["col_b"])):
            if (table, col) not in _local:
                want[(table, col)] = ctx.column(table, col)["n_distinct"]

    used, chosen = 0, {1: [], 2: []}
    for (table, col), n in sorted(want.items(), key=lambda kv: (kv[1], kv[0])):
        if used + n <= config.LOCAL_DISTINCT_BUDGET:
            chosen[table].append(col)
            used += n
        else:
            _local[(table, col)] = None  # over budget -> per-pair Spark join

    for table, cols in chosen.items():
        if not cols:
            continue
        sets = {c: set() for c in cols}
        try:
            _sparkRetry(lambda: _streamDistinct(table, cols, sets))
        except Exception:
            for c in cols:
                _local[(table, c)] = None  # could not prefetch: fall back to the Spark path
            continue
        for c in cols:
            _local[(table, c)] = sets[c]


_BASE_FACTORS = (1.0, 12.0, 1 / 12, 30.4375, 1 / 30.4375, 365.25, 1 / 365.25, 7.0, 1 / 7, 24.0, 1 / 24,
                 60.0, 1 / 60, 3600.0, 1 / 3600, 1000.0, 1 / 1000, 100.0, 1 / 100, 2.54, 1 / 2.54, 0.45359, 2.20462)
_UNIT_FACTORS = tuple(f * s for f in _BASE_FACTORS for s in (1.0, -1.0))  # sign flip: days_to_birth is negative


def _numbers(raw):
    out = []
    for v in raw or ():
        try:
            x = float(v)
            if np.isfinite(x):
                out.append(x)
        except (TypeError, ValueError):
            pass
    return np.array(sorted(set(out)))


def numericRangeScores(items: list) -> dict:
    """Unit-aware numeric check on the distinct values of each pair (driver side, no Spark).

    Finds the unit factor f (months->days 30.4375, years->days 365.25, minutes->hours 1/60, sign flips ...) for which
    the quantiles of A*f best line up with B. Detects 'same quantity, different unit', e.g. Age.in.Month vs age in days.
    Returns {(col_a, col_b): {numeric_score, numeric_factor, numeric_n_a, numeric_n_b}} for pairs with enough numbers.
    """
    qs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    out = {}
    for it in items:
        a, b = it["col_a"], it["col_b"]
        xa, xb = _numbers(_local.get((1, a))), _numbers(_local.get((2, b)))
        if len(xa) < config.NUMERIC_MIN_VALUES or len(xb) < config.NUMERIC_MIN_VALUES:
            continue
        qa, qb = np.quantile(xa, qs), np.quantile(xb, qs)
        best, bestF = 0.0, 1.0
        for f in _UNIT_FACTORS:
            sa = (qa[::-1] if f < 0 else qa) * f  # a negative factor reverses the order of the quantiles
            denom = np.maximum(np.maximum(np.abs(sa), np.abs(qb)), 1e-9)
            score = float(np.mean(np.clip(1 - np.abs(sa - qb) / denom, 0, 1)))
            if score > best + 1e-9 or (abs(score - best) <= 1e-9 and abs(np.log(abs(f))) < abs(np.log(abs(bestF)))):
                best, bestF = score, f
        out[(a, b)] = {"numeric_score": round(best, 4), "numeric_factor": round(bestF, 6),
                       "numeric_n_a": int(len(xa)), "numeric_n_b": int(len(xb))}
    return out


def _normalizeValue(v: str) -> str:
    """Same rule as the Spark path: lowercase, keep [a-z0-9], drop leading zeros ("00123" -> "123")."""
    return re.sub(r"^0+(?=.)", "", re.sub(r"[^a-z0-9]", "", v.strip().lower()))


def _localSet(table: int, col: str, normalized: bool):
    raw = _local.get((table, col))
    if raw is None:
        return None
    if not normalized:
        return raw
    if (table, col) not in _localNorm:
        _localNorm[(table, col)] = {n for n in map(_normalizeValue, raw) if n}
    return _localNorm[(table, col)]


def _distinctValues(table: int, col: str, normalized: bool):
    """Spark fallback: distinct (optionally normalized) values of one column, persisted so every pair reuses it."""
    key = (table, col, normalized)
    with _sparkLock:
        if key not in _distinct:
            ctx.column(table, col)
            c = F.col(_q(col)).cast("string")
            if normalized:  # trim, lowercase, drop punctuation/spaces, drop leading zeros ("00123" -> "123")
                c = F.regexp_replace(F.regexp_replace(F.lower(F.trim(c)), r"[^a-z0-9]", ""), r"^0+(?=.)", "")
            df = (
                _tableDf(table).select(c.alias("value"))
                .where(F.col("value").isNotNull() & (F.col("value") != ""))
                .distinct().persist(StorageLevel.MEMORY_AND_DISK)
            )
            _distinct[key] = (df, df.count())  # count() also materializes the persisted data
        return _distinct[key]


def _result(nA: int, nB: int, inter: int, method: str) -> dict:
    union = nA + nB - inter
    jaccard = inter / union if union else 0.0
    contA = inter / nA if nA else 0.0  # share of A's distinct values found in B
    contB = inter / nB if nB else 0.0
    return {
        "score": round(max(jaccard, contA, contB), 4),
        "jaccard": round(jaccard, 4),
        "containment_a_in_b": round(contA, 4),
        "containment_b_in_a": round(contB, 4),
        "distinct_a": int(nA), "distinct_b": int(nB), "intersection": int(inter),
        "method": method,
    }


def _overlapSpark(col_a: str, col_b: str, normalized: bool, method: str) -> dict:
    a, nA = _distinctValues(1, col_a, normalized)
    b, nB = _distinctValues(2, col_b, normalized)
    return _result(nA, nB, a.join(b, "value", "left_semi").count(), method)


def _overlap(col_a: str, col_b: str, normalized: bool, method: str) -> dict:
    ctx.column(1, col_a), ctx.column(2, col_b)  # validates both names exist
    sa, sb = _localSet(1, col_a, normalized), _localSet(2, col_b, normalized)
    if sa is not None and sb is not None:
        return _result(len(sa), len(sb), len(sa & sb), method)
    return _sparkRetry(lambda: _overlapSpark(col_a, col_b, normalized, method))


@tool(args_schema=PairArgs)
def exactValueMatch(col_a: str, col_b: str) -> dict:
    """Value matching: exact string overlap of the distinct values of two columns (Jaccard and containment both ways).
    Use for clean IDs, codes and numbers."""
    return _overlap(col_a, col_b, normalized=False, method="exactValueMatch")


@tool(args_schema=PairArgs)
def fuzzyValueOverlap(col_a: str, col_b: str) -> dict:
    """Value matching: overlap after normalizing values (trim, lowercase, strip punctuation and leading zeros).
    Use for messy text: names, addresses, mixed case or formatting."""
    return _overlap(col_a, col_b, normalized=True, method="fuzzyValueOverlap")


def cleanupSpark() -> None:
    with _sparkLock:
        for df, _ in _distinct.values():
            try:
                df.unpersist()
            except Exception:  # JVM already gone/stopped: nothing left to free, never fail the run over cleanup
                pass
        _distinct.clear()
        _tables.clear()
        _local.clear()
        _localNorm.clear()


SCHEMA_TOOLS = {t.name: t for t in (editDistanceMatch, tokenNgramMatch, tokenSetMatch, embeddingMatch, nameEmbeddingMatch)}
VALUE_TOOLS = {t.name: t for t in (exactValueMatch, fuzzyValueOverlap)}
