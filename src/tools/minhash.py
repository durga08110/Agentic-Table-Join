"""Deterministic MinHash + LSH banding in numpy (no extra dependencies).

Hashes are zlib.crc32 + seeded universal hash functions, NOT Python's hash(), which is salted per process.
The same strings and the same seed therefore always give the same signature.
"""
import re
import zlib

import numpy as np

from src import config

_P = (1 << 31) - 1  # Mersenne prime; keeps a*x + b inside int64


def normalizeName(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def shingles(name: str, n: int) -> set:
    """Character n-grams of the normalized, boundary-padded name. 'customer_id' -> '^cu','cus',...,'id$'."""
    padded = f"^{normalizeName(name)}$"
    if len(padded) <= n:
        return {padded}
    return {padded[i:i + n] for i in range(len(padded) - n + 1)}


class MinHasher:
    def __init__(self, numPerm: int, seed: int):
        rng = np.random.RandomState(seed)
        self.numPerm = numPerm
        self.a = rng.randint(1, _P, size=numPerm, dtype=np.int64)
        self.b = rng.randint(0, _P, size=numPerm, dtype=np.int64)

    def signature(self, items) -> np.ndarray:
        if not items:
            return np.full(self.numPerm, _P, dtype=np.int64)
        xs = np.array([zlib.crc32(s.encode("utf-8")) % _P for s in sorted(items)], dtype=np.int64)
        hashed = (self.a[:, None] * xs[None, :] + self.b[:, None]) % _P
        return hashed.min(axis=1)


_hasher = None


def getHasher() -> MinHasher:
    global _hasher
    if _hasher is None:
        _hasher = MinHasher(config.MINHASH_PERMS, config.MINHASH_SEED)
    return _hasher


def estimateJaccard(sigA: np.ndarray, sigB: np.ndarray) -> float:
    return float(np.mean(sigA == sigB))


def lshCollision(sigA: np.ndarray, sigB: np.ndarray, bands: int) -> bool:
    """True if the two signatures share at least one identical band (i.e. LSH would bucket them together)."""
    rows = len(sigA) // bands
    return any(
        np.array_equal(sigA[i * rows:(i + 1) * rows], sigB[i * rows:(i + 1) * rows]) for i in range(bands)
    )
