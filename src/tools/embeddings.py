import json
import os
import re
import subprocess
import sys
import tempfile
from functools import lru_cache

import numpy as np

from src import config


@lru_cache(maxsize=1)
def getEmbedder():
    """Loaded once on the driver. Inputs are a handful of short profile strings, so there is nothing to
    distribute; Spark is kept for the parts that touch real data (profiling and value matching)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-large-en-v1.5")


def nameText(name: str, description: str = "") -> str:
    """Only the words of a column name ('pathologic_staging_primary_tumor_pt' -> 'pathologic staging primary tumor pt').
    Values are left out on purpose: two columns can mean the same thing while their value codings differ
    (paper 'Male' vs GDC 'male', stage 'T3' vs 'T3 NOS'), and empty columns have no values at all."""
    words = re.sub(r"[_\W]+", " ", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)).strip().lower()
    return f"{words}: {description.strip()}" if description and description.strip() else words


def profileText(colProfile: dict) -> str:
    """Text embedded for one column: words of the name, dtype, a few frequent and random values."""
    name = re.sub(r"[_\W]+", " ", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", colProfile["name"])).strip().lower()
    clip = lambda v: str(v)[:30]
    top = ", ".join(clip(t["value"]) for t in colProfile["top_values"][:5])
    rnd = ", ".join(clip(v) for v in colProfile["random_values"][:5])
    return f"column {name}; type {colProfile['dtype']}; frequent values: {top}; other values: {rnd}"


def _viaSubprocess(texts: list) -> np.ndarray:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "texts.json"), os.path.join(tmp, "out.npy")
        with open(src, "w", encoding="utf-8") as fh:
            json.dump(texts, fh, ensure_ascii=False)
        proc = subprocess.run([sys.executable, "-m", "src.tools.embed_worker", src, dst], cwd=root, env=env,
                              capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(dst):
            raise RuntimeError(f"embedding worker failed (exit {proc.returncode}): {proc.stderr[-1500:]}")
        return np.load(dst)


def generateEmbeddings(texts: list) -> np.ndarray:
    """Disk-cached by the texts themselves; computed in a child process unless EMBED_IN_SUBPROCESS=0."""
    from src.tools.cache import loadJson, saveJson, sha

    key = sha("emb-v1", "all-MiniLM-L6-v2", json.dumps(texts, ensure_ascii=False))
    if config.USE_PROFILE_CACHE:
        hit = loadJson("embeddings", key)
        if hit is not None:
            return np.asarray(hit, dtype=float)
    if config.EMBED_IN_SUBPROCESS:
        vecs = _viaSubprocess(texts)
    else:
        model = getEmbedder()
        vecs = np.asarray(model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True))
    if config.USE_PROFILE_CACHE:
        saveJson("embeddings", key, np.asarray(vecs).tolist())
    return np.asarray(vecs)
