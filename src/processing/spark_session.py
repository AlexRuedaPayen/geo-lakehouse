
import json
from pathlib import Path

from pyspark.sql import SparkSession

def create_spark_session(
    app_name: str | None = None,
    master: str | None = None,
    config_path: str = "configs/pipeline.json",
) -> SparkSession:
    """Create a reusable and configurable Spark session."""

    config = json.loads(
        Path(config_path).read_text(encoding="utf-8")
    )

    spark_config = config["spark"]

    builder = (
        SparkSession.builder
        .appName(app_name or spark_config["app_name"])
        .config(
            "spark.sql.shuffle.partitions",
            str(spark_config["shuffle_partitions"]),
        )
        .config(
            "spark.sql.session.timeZone",
            spark_config["timezone"],
        )
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "true")
    )

    if master is not None:
        builder = builder.master(master)

    spark = builder.getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    return spark