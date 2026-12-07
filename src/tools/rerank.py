"""Cross-encoder reranker for names-only matches.

Embeddings/bi-encoders score each column on its own and compare vectors; a cross-encoder reads BOTH descriptions
together, so it is better at telling the true counterpart from same-topic neighbours (alcohol_consumption vs
alcohol_frequency / alcohol_history / alcohol_type). Used only to rank/prune MAP_ONLY matches (never to create candidates,
never to touch value-verified JOIN pairs). Any failure (no model, no network) leaves the pipeline's output unchanged.
"""
import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache

import numpy as np

from src import config
from src.tools import matching
from src.tools.cache import loadJson, saveJson, sha
from src.tools.embeddings import nameText


@lru_cache(maxsize=1)
def getReranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL)


def _viaSubprocess(pairs: list) -> np.ndarray:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "pairs.json"), os.path.join(tmp, "out.npy")
        with open(src, "w", encoding="utf-8") as fh:
            json.dump(pairs, fh, ensure_ascii=False)
        proc = subprocess.run([sys.executable, "-m", "src.tools.rerank_worker", src, dst, config.RERANK_MODEL],
                              cwd=root, env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(dst):
            raise RuntimeError(f"rerank worker failed (exit {proc.returncode}): {proc.stderr[-1500:]}")
        return np.load(dst)


def rerankScores(pairs: list) -> np.ndarray:
    """Relevance in 0..1 for each (text_a, text_b); disk-cached on the texts."""
    key = sha("rerank-v1", config.RERANK_MODEL, json.dumps(pairs, ensure_ascii=False))
    if config.USE_PROFILE_CACHE:
        hit = loadJson("rerank", key)
        if hit is not None:
            return np.asarray(hit, dtype=float)
    if config.RERANK_IN_SUBPROCESS:
        scores = _viaSubprocess(pairs)
    else:
        logits = np.asarray(getReranker().predict([tuple(p) for p in pairs], batch_size=32, show_progress_bar=False), dtype=float)
        scores = 1.0 / (1.0 + np.exp(-logits))
    if config.USE_PROFILE_CACHE:
        saveJson("rerank", key, np.asarray(scores).tolist())
    return np.asarray(scores)


def _columnText(table: int, name: str, profile: dict) -> str:
    col = profile["columns"][name]
    samples = ", ".join(str(t["value"])[:25] for t in col.get("top_values", [])[:3])
    text = nameText(name, matching._descriptions.get((table, name), ""))
    return f"{text}. Type {col['dtype']}." + (f" Example values: {samples}." if samples else "")


def applyReranker(matches: list, p1: dict, p2: dict) -> tuple:
    """Add rerank_score to every match; among the MAP_ONLY matches of one Table-1 column keep only the best
    RERANK_TOP_N (others become status 'no'). Returns (matches, warnings)."""
    if not config.USE_RERANKER or not matches:
        return matches, []
    try:
        pairs = [[_columnText(1, m["col_a"], p1), _columnText(2, m["col_b"], p2)] for m in matches]
        scores = rerankScores(pairs)
    except Exception as e:  # reranking is an enhancement: never fail the run over it
        return matches, [f"reranker skipped ({type(e).__name__}: {str(e)[:200]})"]
    for m, s in zip(matches, scores):
        m["rerank_score"] = round(float(s), 4)
    byCol = {}
    for m in matches:
        if m["status"] == "MAP_ONLY":
            byCol.setdefault(m["col_a"], []).append(m)
    for col, group in byCol.items():
        group.sort(key=lambda m: (-m["rerank_score"], -m["schema_score"], m["col_b"]))
        for rank, m in enumerate(group, start=1):
            if rank > config.RERANK_TOP_N:
                m["status"], m["is_mapping"] = "no", False
                m["reason"] = f"[reranked out: rank {rank} of {len(group)} for {col}, score {m['rerank_score']:.2f}] {m['reason']}"
    return matches, []
