
from pyspark.sql import functions as F

from src.processing.spark_session import create_spark_session
from src.mobility.stay_points import detect_stay_points
from src.mobility.trips import reconstruct_trips

BATCH_ID = "8888bd521d8244e197467160916edd41"

SILVER_PATH = (
    "data/silver/telecom_events/"
    f"batch_id={BATCH_ID}"
)

def main():
    spark = create_spark_session(
        app_name="GeoLakehouse-Trips",
        master="local[2]",
    )

    try:
        events = spark.read.parquet(SILVER_PATH)

        stays = detect_stay_points(events)

        trips = reconstruct_trips(stays).cache()

        print("\n=== TRIP SUMMARY ===")

        trips.agg(
            F.count("*").alias("total_trips"),
            F.countDistinct("device_id").alias("devices"),
            F.round(
                F.avg("distance_km"), 2
            ).alias("avg_distance_km"),
            F.round(
                F.avg("duration_min"), 2
            ).alias("avg_duration_min"),
            F.round(
                F.avg("speed_kmh"), 2
            ).alias("avg_speed_kmh"),
            F.round(
                F.sum("distance_km"), 2
            ).alias("total_distance_km"),
        ).show(truncate=False)

        print("\n=== TOP ORIGIN-DESTINATION FLOWS ===")

        (
            trips.groupBy(
                "origin_zone_id",
                "destination_zone_id",
            )
            .count()
            .orderBy(F.desc("count"))
            .show(15)
        )

        print("\n=== HOURLY MOBILITY ===")

        (
            trips.groupBy("departure_hour")
            .count()
            .orderBy("departure_hour")
            .show(24)
        )

        print("\n=== SAMPLE TRIPS ===")

        (
            trips.select(
                "device_id",
                "origin_zone_id",
                "destination_zone_id",
                "start_time",
                "end_time",
                "duration_min",
                F.round("distance_km", 2).alias("distance_km"),
                F.round("speed_kmh", 2).alias("speed_kmh"),
            )
            .orderBy("device_id", "start_time")
            .show(20, truncate=False)
        )

        trips.unpersist()

    finally:
        spark.stop()

if __name__ == "__main__":
    main()