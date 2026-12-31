
from pyspark.sql import functions as F

from src.processing.spark_session import create_spark_session
from src.mobility.stay_points import detect_stay_points

BATCH_ID = "8888bd521d8244e197467160916edd41"

SILVER_PATH = (
    "data/silver/telecom_events/"
    f"batch_id={BATCH_ID}"
)

def main():
    spark = create_spark_session(
        app_name="GeoLakehouse-StayPoints",
        master="local[2]",
    )

    try:
        events = spark.read.parquet(SILVER_PATH)

        stays = detect_stay_points(events).cache()

        print("\n=== STAY POINTS SUMMARY ===")

        stays.agg(
            F.count("*").alias("total_stays"),
            F.countDistinct("device_id").alias("devices"),
            F.countDistinct("zone_id").alias("zones"),
            F.round(
                F.avg("duration_minutes"), 2
            ).alias("avg_duration_min"),
            F.round(
                F.avg("observation_count"), 2
            ).alias("avg_observations"),
        ).show(truncate=False)

        print("\n=== TOP ZONES ===")

        (
            stays.groupBy("zone_id")
            .count()
            .orderBy(F.desc("count"))
            .show(10)
        )

        print("\n=== SAMPLE STAY POINTS ===")

        (
            stays.select(
                "device_id",
                "zone_id",
                "arrival_time",
                "departure_time",
                "duration_minutes",
                "observation_count",
            )
            .orderBy("device_id", "arrival_time")
            .show(20, truncate=False)
        )

        stays.unpersist()

    finally:
        spark.stop()

if __name__ == "__main__":
    main()