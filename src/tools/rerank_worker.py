"""Child process that scores (text_a, text_b) pairs with a cross-encoder, so torch stays out of the notebook/Spark process.
   python -m src.tools.rerank_worker <pairs.json> <out.npy> <model>"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402


def main() -> None:
    pairs = json.load(open(sys.argv[1], encoding="utf-8"))
    if os.getenv("RERANK_WORKER_TOY"):  # offline tests only
        from tests.fake_llm import ToyReranker

        logits = ToyReranker().predict(pairs)
    else:
        from sentence_transformers import CrossEncoder

        logits = CrossEncoder(sys.argv[3]).predict([tuple(p) for p in pairs], batch_size=32, show_progress_bar=False)
    np.save(sys.argv[2], 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=float))))  # sigmoid -> 0..1


if __name__ == "__main__":
    main()
