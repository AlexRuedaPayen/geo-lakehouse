
import json
from pathlib import Path

from pyspark.sql import functions as F

from src.processing.spark_session import create_spark_session

def main():

    config = json.loads(
        Path("configs/pipeline.json").read_text(
            encoding="utf-8"
        )
    )

    spark = create_spark_session(
        app_name="GeoLakehouse-SparkTest",
        master=config["spark"]["master"],
    )

    try:
        print(f"Spark version: {spark.version}")
        print(f"Spark master: {spark.sparkContext.master}")

        print("\n--- Basic Spark computation ---")

        spark.range(5).show()

        print("\n--- Reading telecom events ---")

        events = spark.read.parquet(
            "data/synthetic/telecom_events.parquet"
        )

        events.printSchema()

        events.show(5, truncate=False)

        print("\n--- Dataset metrics ---")

        events.agg(
            F.count("*").alias("total_events"),
            F.countDistinct("device_id").alias("devices"),
            F.countDistinct("cell_id").alias("active_cells"),
            F.countDistinct("event_id").alias("unique_events"),
        ).show()

        print("\n--- Events by type ---")

        (
            events.groupBy("event_type")
            .count()
            .orderBy(F.desc("count"))
            .show()
        )

        input("\nPress Enter to stop Spark...")

    finally:
        spark.stop()

if __name__ == "__main__":
    main()