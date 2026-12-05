import os

from pyspark.sql import SparkSession


def getSparkSession() -> SparkSession:
    spark = (
        SparkSession.builder.appName("TableJoinAgent")
        .master(os.getenv("SPARK_MASTER", "yarn"))
        .config("spark.submit.deployMode", "client")
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "16g"))
        .config("spark.driver.maxResultSize", os.getenv("SPARK_MAX_RESULT_SIZE", "2g"))
        .config("spark.executor.memory", "8g")
        .config("spark.executor.instances", "10")
        .config("spark.sql.shuffle.partitions", "10")
        .getOrCreate()
    )
    return spark


def resetSparkSession() -> SparkSession:
    """Throw away a dead/broken session (JVM crashed, gateway closed) and start a fresh one.

    SparkSession.stop() fails when the JVM is already gone and getOrCreate() would hand back the dead context,
    so the cached Python-side handles are cleared explicitly.
    """
    from pyspark import SparkContext

    try:
        active = SparkSession.getActiveSession()
        if active is not None:
            active.stop()
    except Exception:
        pass
    try:
        if SparkContext._gateway is not None:
            SparkContext._gateway.shutdown()
    except Exception:
        pass
    SparkContext._active_spark_context = None
    SparkContext._gateway = None
    SparkContext._jvm = None
    SparkSession._instantiatedSession = None
    SparkSession._activeSession = None
    return getSparkSession()


def sparkDiagnostics() -> dict:
    """Notebook helper: requested vs real driver heap. spark.driver.memory only applies when YOUR call starts the JVM;
    if a session already existed, the two numbers differ (restart the kernel and call getSparkSession() first)."""
    spark = getSparkSession()
    rt = spark._jvm.Runtime.getRuntime()
    info = {
        "master": spark.sparkContext.master,
        "driver_memory_requested": spark.sparkContext.getConf().get("spark.driver.memory", "(not set)"),
        "jvm_max_heap_MB": round(rt.maxMemory() / 1024 ** 2),
        "jvm_used_heap_MB": round((rt.totalMemory() - rt.freeMemory()) / 1024 ** 2),
    }
    print(info)
    return info
