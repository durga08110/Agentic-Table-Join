"""Child process that turns texts into embeddings, so torch never loads inside the notebook/Spark process.
   python -m src.tools.embed_worker <texts.json> <out.npy>"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402


def main() -> None:
    texts = json.load(open(sys.argv[1], encoding="utf-8"))
    if os.getenv("EMBED_WORKER_TOY"):  # used by the offline tests only
        from tests.fake_llm import ToyEmbedder

        vecs = ToyEmbedder().encode(texts)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("BAAI/bge-large-en-v1.5")
        vecs = model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    np.save(sys.argv[2], np.asarray(vecs))


if __name__ == "__main__":
    main()
