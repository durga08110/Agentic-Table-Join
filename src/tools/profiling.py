import json

from langchain_core.tools import tool
from pyspark import StorageLevel
from pyspark.sql import Window
from pyspark.sql import functions as F

from src import config
from src.tools.cache import dataFingerprint, loadJson, saveJson, sha
from src.tools.sparkSession import getSparkSession

PROFILE_VERSION = "profile-v2"


def _q(col: str) -> str:
    return "`" + col.replace("`", "``") + "`"


def _lit(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\\'")


def _topPerColumn(df, orderBy, k, buckets=64):
    """Top-k rows per col_name without a single-partition sort on huge columns.

    Stage 1 keeps the top-k inside each (col_name, hash bucket); stage 2 takes the top-k of those
    survivors. A global top-k row is always in the top-k of its own bucket, so the result is exact.
    """
    salted = df.withColumn("_salt", F.pmod(F.xxhash64(F.col("val")), F.lit(buckets)))
    w1 = Window.partitionBy("col_name", "_salt").orderBy(*orderBy)
    stage1 = salted.withColumn("_r1", F.row_number().over(w1)).where(F.col("_r1") <= k)
    w2 = Window.partitionBy("col_name").orderBy(*orderBy)
    return stage1.withColumn("_r2", F.row_number().over(w2)).where(F.col("_r2") <= k)


def computeProfile(path, label, topK, nRandom, seed, sampleFraction) -> dict:
    """One Spark pass over the table (all columns melted into col_name/val), then small collects."""
    spark = getSparkSession()
    df = spark.read.csv(path, header=True, inferSchema=True)
    if sampleFraction < 1.0:
        df = df.sample(withReplacement=False, fraction=sampleFraction, seed=seed)

    cols = df.columns
    dtypes = {f.name: f.dataType.simpleString() for f in df.schema.fields}
    stackArgs = ", ".join(f"'{_lit(c)}', CAST({_q(c)} AS STRING)" for c in cols)
    melted = df.select(F.expr(f"stack({len(cols)}, {stackArgs}) AS (col_name, val)"))
    counts = melted.groupBy("col_name", "val").count().persist(StorageLevel.MEMORY_AND_DISK)

    try:
        statsRows = counts.groupBy("col_name").agg(
            F.sum("count").alias("n_rows"),
            F.sum(F.when(F.col("val").isNull(), F.col("count")).otherwise(0)).alias("n_null"),
            F.sum(F.when(F.col("val").isNotNull(), 1).otherwise(0)).alias("n_distinct"),
        ).collect()

        nonNull = counts.where(F.col("val").isNotNull())

        # 1) top-K most frequent values (ties broken by value -> deterministic)
        topRows = (
            _topPerColumn(nonNull, [F.col("count").desc(), F.col("val").asc()], topK)
            .select("col_name", "val", "count", "_r2").collect()
        )

        # 2) seeded "random" values: order by a hash of (seed, column, value). Unlike rand(seed) this does not
        #    depend on partitioning, so the same data + seed always gives the same values.
        pool = nonNull.withColumn("rnd", F.xxhash64(F.lit(seed), F.col("col_name"), F.col("val")))
        poolRows = (
            _topPerColumn(pool, [F.col("rnd").asc(), F.col("val").asc()], topK + nRandom)
            .select("col_name", "val", "_r2").collect()
        )
    finally:
        counts.unpersist()

    topBy, poolBy = {}, {}
    for r in sorted(topRows, key=lambda r: (r["col_name"], r["_r2"])):
        topBy.setdefault(r["col_name"], []).append({"value": r["val"], "count": int(r["count"])})
    for r in sorted(poolRows, key=lambda r: (r["col_name"], r["_r2"])):
        poolBy.setdefault(r["col_name"], []).append(r["val"])
    stats = {r["col_name"]: r for r in statsRows}
    nRows = max((int(s["n_rows"]) for s in stats.values()), default=0)

    columns = {}
    for c in cols:
        s = stats.get(c)
        nNull = int(s["n_null"]) if s else 0
        nDistinct = int(s["n_distinct"]) if s else 0
        nonNullRows = max(nRows - nNull, 0)
        top = topBy.get(c, [])
        topSet = {t["value"] for t in top}
        # random values come from the pool of smallest hashes, minus the frequent values already shown
        rand = [v for v in poolBy.get(c, []) if v not in topSet][:nRandom]
        columns[c] = {
            "name": c,
            "dtype": dtypes[c],
            "null_pct": round(nNull / nRows, 6) if nRows else 0.0,
            "n_nonnull": nonNullRows,
            "n_distinct": nDistinct,
            "distinct_ratio": round(nDistinct / nonNullRows, 4) if nonNullRows else 0.0,
            "top_values": top,
            "random_values": rand,
        }

    return {
        "table": label, "path": path, "n_rows": nRows, "n_cols": len(cols),
        "sample_fraction": sampleFraction, "seed": seed, "columns": columns,
    }


def getProfile(path: str, label: str) -> dict:
    """Profile with disk cache keyed by the data fingerprint + every profiling parameter."""
    fp = dataFingerprint(path) if config.USE_PROFILE_CACHE else None
    key = None
    if fp:
        key = sha(PROFILE_VERSION, fp, config.TOP_K_FREQUENT, config.N_RANDOM_VALUES,
                  config.PROFILE_SEED, config.PROFILE_SAMPLE_FRACTION)
        hit = loadJson("profiles", key)
        if hit:
            hit.update({"table": label, "path": path, "from_cache": True, "profile_key": key})
            return hit

    profile = computeProfile(path, label, config.TOP_K_FREQUENT, config.N_RANDOM_VALUES,
                             config.PROFILE_SEED, config.PROFILE_SAMPLE_FRACTION)
    profile.update({"from_cache": False, "profile_key": key})
    if key:
        saveJson("profiles", key, profile)
    return profile


def _short(v) -> str:
    return str(v).replace("\n", " ")[: config.MAX_VALUE_CHARS]


def profileForPrompt(profile: dict, only=None) -> str:
    """Compact, one-line-per-column view that goes into LLM prompts."""
    lines = []
    for name, c in profile["columns"].items():
        if only is not None and name not in only:
            continue
        top = json.dumps([_short(t["value"]) for t in c["top_values"]], ensure_ascii=False)
        rnd = json.dumps([_short(v) for v in c["random_values"]], ensure_ascii=False)
        lines.append(
            f"- {name} | {c['dtype']} | non-null {c.get('n_nonnull', '?')}/{profile['n_rows']} | distinct {c['n_distinct']} "
            f"(ratio {c['distinct_ratio']}) | top{config.TOP_K_FREQUENT} {top} | rand{config.N_RANDOM_VALUES} {rnd}"
        )
    return "\n".join(lines)


@tool
def dataProfiling(filePath: str) -> str:
    """Profile one CSV: per column dtype, null %, distinct count, top-10 frequent values and 5 seeded random values."""
    return profileForPrompt(getProfile(filePath, "Table"))
