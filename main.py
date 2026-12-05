import argparse
import os

from src import config

# GOOGLE_API_KEY must come from the environment (export GOOGLE_API_KEY=...); never hard-code it in source.


def main():
    import faulthandler

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    # if the process dies from a native crash (segfault/OOM abort) this file shows where
    faulthandler.enable(file=open(os.path.join(config.OUTPUT_DIR, "faulthandler.log"), "w"), all_threads=True)
    ap = argparse.ArgumentParser(description="Find joinable columns between two CSV tables.")
    ap.add_argument("--table1", default=config.TABLE1_PATH)
    ap.add_argument("--table2", default=config.TABLE2_PATH)
    ap.add_argument("--no-cache", action="store_true", help="ignore the profile and LLM-decision caches")
    args = ap.parse_args()

    if args.no_cache:
        config.USE_PROFILE_CACHE = False
        config.USE_DECISION_CACHE = False
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("Set GOOGLE_API_KEY in your environment first.")

    from src.graph.workflow import buildGraph
    from src.tools.sparkSession import getSparkSession

    app = buildGraph()
    try:
        for update in app.stream({"table1Path": args.table1, "table2Path": args.table2, "warnings": []},
                                 stream_mode="updates"):
            for node, delta in update.items():
                extra = ""
                if node == "coverage" and delta:
                    c = delta["coverage"]
                    extra = f" coverage={c['coverage_metric']:.0%} embeddings_needed={c['embeddings_needed']}"
                print(f"[{node}] done{extra}")
                for w in (delta or {}).get("warnings", []):
                    print(f"   warning: {w}")
    finally:
        # Stop the EXISTING session only. getSparkSession() would call getOrCreate() and try to start a new one,
        # which is what raised 'Connection refused' when the JVM had already died.
        try:
            from pyspark.sql import SparkSession

            active = SparkSession.getActiveSession()
            if active is not None:
                active.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
