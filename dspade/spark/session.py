"""Spark session factory used by the streaming job, the tests and the Kaggle kernels."""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

GRAPHFRAMES_VERSION = "0.12.3"


def graphframes_package(spark_version: str) -> str:
    """Maven coordinate of GraphFrames for the running Spark line (verified on Maven Central)."""
    if spark_version.startswith("3."):
        return f"io.graphframes:graphframes-spark3_2.12:{GRAPHFRAMES_VERSION}"
    return f"io.graphframes:graphframes-spark4_2.13:{GRAPHFRAMES_VERSION}"


def make_session(app: str = "dspade", master: str = "local[*]", graphframes: bool = False,
                 driver_memory: str = "2g", shuffle_partitions: int = 8, conf: dict | None = None):
    """Create a SparkSession whose Python workers can import :mod:`dspade`.

    GraphFrames is taken from local jars when ``DSPADE_JARS`` points to a directory that
    contains them (offline clusters), otherwise it is resolved from Maven Central.
    """
    import pyspark
    from pyspark.sql import SparkSession

    repo = str(Path(__file__).resolve().parents[2])
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if repo not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([repo] + paths)
    b = (SparkSession.builder.master(master).appName(app)
         .config("spark.ui.enabled", "false")
         .config("spark.driver.memory", driver_memory)
         .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
         .config("spark.speculation", "false")           # one task per partition state, never two
         .config("spark.task.maxFailures", "1")
         .config("spark.python.worker.reuse", "true")
         .config("spark.sql.execution.arrow.pyspark.enabled", "true")
         .config("spark.executorEnv.PYTHONPATH", os.environ["PYTHONPATH"]))
    if graphframes:
        jar_dir = os.environ.get("DSPADE_JARS")
        jars = sorted(glob.glob(os.path.join(jar_dir, "*.jar"))) if jar_dir else []
        if jars:
            b = b.config("spark.jars", ",".join(jars))
        else:
            b = b.config("spark.jars.packages", graphframes_package(pyspark.__version__))
    for key, val in (conf or {}).items():
        b = b.config(key, str(val))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
