"""Central knobs. Every value can be overridden with an environment variable of the same name."""
import os


def _env(name, default, cast=str):
    raw = os.getenv(name)
    if raw is None:
        return default
    if cast is bool:
        return raw.strip().lower() in ("1", "true", "yes")
    return cast(raw)


# ---- LLM -------------------------------------------------------------------
MODEL_NAME = _env("JOIN_AGENT_MODEL", "gemini-3.5-flash-lite")
TEMPERATURE = _env("JOIN_AGENT_TEMPERATURE", 0.0, float)

# ---- Input / output --------------------------------------------------------
TABLE1_PATH = _env("TABLE1_PATH", "hdfs:///tmp/table1.csv")
TABLE2_PATH = _env("TABLE2_PATH", "hdfs:///tmp/table2.csv")
OUTPUT_DIR = _env("OUTPUT_DIR", "outputs")
CACHE_DIR = _env("CACHE_DIR", ".cache")

# ---- Profiling -------------------------------------------------------------
TOP_K_FREQUENT = _env("TOP_K_FREQUENT", 10, int)        # most frequent values per column
N_RANDOM_VALUES = _env("N_RANDOM_VALUES", 5, int)        # extra seeded-random values per column
PROFILE_SEED = _env("PROFILE_SEED", 42, int)
PROFILE_SAMPLE_FRACTION = _env("PROFILE_SAMPLE_FRACTION", 1.0, float)  # <1.0 = profile a seeded row sample
MAX_VALUE_CHARS = _env("MAX_VALUE_CHARS", 40, int)       # truncation of values shown to the LLM

# ---- MinHash / LSH (column-name n-gram sketches) ---------------------------
NGRAM_SIZE = _env("NGRAM_SIZE", 3, int)
MINHASH_PERMS = _env("MINHASH_PERMS", 128, int)
LSH_BANDS = _env("LSH_BANDS", 32, int)                   # 32 bands x 4 rows ~ 0.42 Jaccard threshold
MINHASH_SEED = _env("MINHASH_SEED", 7, int)

# ---- Schema stage ----------------------------------------------------------
SCHEMA_SCORE_THRESHOLD = _env("SCHEMA_SCORE_THRESHOLD", 0.5, float)  # pair counts as "covering" its columns
COVERAGE_TARGET = _env("COVERAGE_TARGET", 0.8, float)    # below this -> ask LLM for embedding pairs
TOP_K_CANDIDATES = _env("TOP_K_CANDIDATES", 400, int)     # total pairs sent to value matching (raised for many-to-many)
TOP_K_PER_SOURCE = _env("TOP_K_PER_SOURCE", 8, int)      # max Table-2 matches kept per single Table-1 column
MAX_EMBED_PAIRS = _env("MAX_EMBED_PAIRS", 800, int)
NAME_TOP_K_PER_SOURCE = _env("NAME_TOP_K_PER_SOURCE", 5, int)   # candidate generation: best Table-2 columns by NAME similarity per Table-1 column
NAME_MIN_SCORE = _env("NAME_MIN_SCORE", 0.4, float)
LLM_BATCH_PAIRS = _env("LLM_BATCH_PAIRS", 40, int)              # pairs per LLM call in the value-plan and verdict stages
EMBED_TOP_K_PER_SOURCE = _env("EMBED_TOP_K_PER_SOURCE", 5, int)  # embedding stage: best Table-2 columns kept per Table-1 column
EMBED_MIN_COSINE = _env("EMBED_MIN_COSINE", 0.3, float)
MAP_ONLY_MIN_SCHEMA = _env("MAP_ONLY_MIN_SCHEMA", 0.6, float)  # strong name match + different value coding -> MAP_ONLY
FALLBACK_CANDIDATES = _env("FALLBACK_CANDIDATES", 3, int)  # used only if nothing reaches the threshold

# ---- Value stage / verdict -------------------------------------------------
VALUE_SCORE_THRESHOLD = _env("VALUE_SCORE_THRESHOLD", 0.5, float)
VALUE_SCORE_FLOOR = _env("VALUE_SCORE_FLOOR", 0.1, float)  # hard gate: below this a pair is never joinable
LOW_CARDINALITY_MAX_DISTINCT = _env("LOW_CARDINALITY_MAX_DISTINCT", 20, int)
KEY_LIKE_DISTINCT_RATIO = _env("KEY_LIKE_DISTINCT_RATIO", 0.95, float)
SCORE_WEIGHT_SCHEMA = _env("SCORE_WEIGHT_SCHEMA", 0.4, float)
SCORE_WEIGHT_VALUE = _env("SCORE_WEIGHT_VALUE", 0.6, float)
MIN_NONNULL_FRACTION = _env("MIN_NONNULL_FRACTION", 0.0, float)  # below this a column is "sparse": value overlap is not evidence
MIN_NONNULL_ROWS = _env("MIN_NONNULL_ROWS", 10, int)             # ...and so is a column with fewer non-null rows than this
LOCAL_DISTINCT_BUDGET = _env("LOCAL_DISTINCT_BUDGET", 2000000, int)  # max distinct values held in driver memory in total for overlap checks (smallest columns first; the rest is compared in Spark). 0 = always use Spark. Lower it if the kernel dies.
NAME_EMBED_TOP_K_PER_SOURCE = _env("NAME_EMBED_TOP_K_PER_SOURCE", 5, int)  # candidate channel: embedding of the column NAME only (stable when value codings differ)
NAME_EMBED_MIN_COSINE = _env("NAME_EMBED_MIN_COSINE", 0.45, float)
VALUE_OVERRIDE_MIN = _env("VALUE_OVERRIDE_MIN", 0.8, float)            # value overlap at/above this overrides a "names differ" verdict ...
VALUE_OVERRIDE_MIN_INTERSECTION = _env("VALUE_OVERRIDE_MIN_INTERSECTION", 3, int)  # ... if at least this many distinct values are shared
NUMERIC_MATCH_MIN = _env("NUMERIC_MATCH_MIN", 0.9, float)              # numeric-distribution similarity (after unit conversion) that overrides "names differ"
NUMERIC_MIN_VALUES = _env("NUMERIC_MIN_VALUES", 5, int)                # distinct numeric values needed on BOTH sides
USE_COLUMN_DESCRIPTIONS = _env("USE_COLUMN_DESCRIPTIONS", True, bool)  # LLM glossary (cached): expands abbreviations, feeds the name-embedding channel
DESC_BATCH = _env("DESC_BATCH", 80, int)
DESCRIPTIONS_JSON_1 = _env("DESCRIPTIONS_JSON_1", "", str)             # optional {"column": "description"} files, e.g. the GDC data dictionary
DESCRIPTIONS_JSON_2 = _env("DESCRIPTIONS_JSON_2", "", str)
USE_RERANKER = _env("USE_RERANKER", True, bool)                        # cross-encoder rerank of names-only (MAP_ONLY) matches
RERANK_MODEL = _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2", str)  # e.g. "BAAI/bge-reranker-base" for a stronger, heavier model
RERANK_TOP_N = _env("RERANK_TOP_N", 2, int)                            # keep the N best-reranked MAP_ONLY targets per Table-1 column
RERANK_IN_SUBPROCESS = _env("RERANK_IN_SUBPROCESS", True, bool)
EMBED_IN_SUBPROCESS = _env("EMBED_IN_SUBPROCESS", True, bool)  # run the embedding model in a child process (keeps torch out of the notebook/Spark process)
MAX_WORKERS = _env("MAX_WORKERS", 4, int)                # parallel tool calls inside a stage

# ---- Caching / reproducibility --------------------------------------------
USE_PROFILE_CACHE = _env("USE_PROFILE_CACHE", True, bool)
USE_DECISION_CACHE = _env("USE_DECISION_CACHE", True, bool)

# ---- Report / plot (the figure used to grow with the number of columns and could need several GB) ----
PLOT_ENABLED = _env("PLOT_ENABLED", False, bool)      # the PNG is off by default; set PLOT_ENABLED=1 to draw it
PLOT_MAX_PAIRS = _env("PLOT_MAX_PAIRS", 40, int)      # pairs drawn in the PNG (best first); all pairs stay in join_result.json
PLOT_DPI = _env("PLOT_DPI", 110, int)
CONSOLE_MAX_ROWS = _env("CONSOLE_MAX_ROWS", 40, int)  # rows printed in the notebook
