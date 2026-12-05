"""Tiny JSON disk cache + data fingerprinting.

Profiles are cached under a key built from a fingerprint of the input files
(path + size + modification time of every file), so the same data is never profiled twice
and the "random" sample values stay frozen between runs.
"""
import hashlib
import json
import os

from src import config


def sha(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def _file(namespace: str, key: str) -> str:
    folder = os.path.join(config.CACHE_DIR, namespace)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{key}.json")


def loadJson(namespace: str, key: str):
    path = _file(namespace, key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None  # corrupt cache entry -> behave like a miss


def saveJson(namespace: str, key: str, obj) -> None:
    path = _file(namespace, key)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)
    os.replace(tmp, path)  # atomic


def dataFingerprint(path: str):
    """sha256 over (file path, length, mtime) of every file under `path`.

    Uses the Hadoop FileSystem API through Spark's JVM, so it works for hdfs://, file:// and s3a://.
    Returns None when the fingerprint cannot be computed (caching is then skipped, never guessed).
    """
    try:
        from src.tools.sparkSession import getSparkSession

        spark = getSparkSession()
        jvm = spark._jvm
        hPath = jvm.org.apache.hadoop.fs.Path(path)
        fs = hPath.getFileSystem(spark._jsc.hadoopConfiguration())
        it = fs.listFiles(hPath, True)  # recursive; on a plain file it yields that file
        entries = []
        while it.hasNext():
            st = it.next()
            entries.append((st.getPath().toString(), int(st.getLen()), int(st.getModificationTime())))
        if not entries:
            return None
        entries.sort()
        return sha(json.dumps(entries))
    except Exception:
        local = path[len("file://"):] if path.startswith("file://") else path
        try:
            st = os.stat(local)
            return sha(local, st.st_size, int(st.st_mtime))
        except OSError:
            return None
