
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance using Spark expressions."""

    dlat = F.radians(lat2 - lat1)
    dlon = F.radians(lon2 - lon1)

    a = (
        F.pow(F.sin(dlat / 2), 2)
        + F.cos(F.radians(lat1))
        * F.cos(F.radians(lat2))
        * F.pow(F.sin(dlon / 2), 2)
    )

    a = F.least(
        F.lit(1.0),
        F.greatest(F.lit(0.0), a),
    )

    return 6371.0088 * 2 * F.asin(F.sqrt(a))

def reconstruct_trips(
    stays: DataFrame,
    min_duration_minutes: int = 5,
    max_duration_minutes: int = 180,
    min_distance_km: float = 1.6,
    max_speed_kmh: float = 150.0,
) -> DataFrame:
    """Reconstruct candidate trips between consecutive stays."""

    window = (
        Window
        .partitionBy("device_id")
        .orderBy("arrival_time", "stay_id")
    )

    # Retrieve the next stay
    trips = (
        stays
        .withColumn(
            "destination_stay_id",
            F.lead("stay_id").over(window),
        )
        .withColumn(
            "destination_zone_id",
            F.lead("zone_id").over(window),
        )
        .withColumn(
            "end_time",
            F.lead("arrival_time").over(window),
        )
        .withColumn(
            "destination_latitude",
            F.lead("latitude").over(window),
        )
        .withColumn(
            "destination_longitude",
            F.lead("longitude").over(window),
        )
        .withColumn(
            "destination_stay_minutes",
            F.lead("duration_minutes").over(window),
        )
    )

    # Rename origin columns
    trips = (
        trips
        .withColumnRenamed("stay_id", "origin_stay_id")
        .withColumnRenamed("zone_id", "origin_zone_id")
        .withColumnRenamed("departure_time", "start_time")
        .withColumnRenamed("latitude", "origin_latitude")
        .withColumnRenamed("longitude", "origin_longitude")
        .withColumnRenamed(
            "duration_minutes",
            "origin_stay_minutes",
        )
    )

    # Retain transitions between different zones
    trips = trips.filter(
        F.col("destination_zone_id").isNotNull()
        & (
            F.col("origin_zone_id")
            != F.col("destination_zone_id")
        )
    )

    # Calculate trip duration
    trips = trips.withColumn(
        "duration_min",
        (
            F.col("end_time").cast("long")
            - F.col("start_time").cast("long")
        ) / 60.0,
    )

    trips = trips.filter(
        F.col("duration_min").between(
            min_duration_minutes,
            max_duration_minutes,
        )
    )

    # Calculate straight-line distance
    trips = trips.withColumn(
        "distance_km",
        haversine_km(
            F.col("origin_latitude"),
            F.col("origin_longitude"),
            F.col("destination_latitude"),
            F.col("destination_longitude"),
        ),
    )

    # Calculate estimated average speed
    trips = trips.withColumn(
        "speed_kmh",
        F.col("distance_km")
        / (F.col("duration_min") / 60.0),
    )

    # Filter implausible movements
    trips = trips.filter(
        (F.col("distance_km") >= min_distance_km)
        & (F.col("speed_kmh") <= max_speed_kmh)
    )

    # Local time features
    trips = (
        trips
        .withColumn(
            "local_start_time",
            F.from_utc_timestamp(
                "start_time",
                "Europe/Luxembourg",
            ),
        )
        .withColumn(
            "trip_date",
            F.to_date("local_start_time"),
        )
        .withColumn(
            "departure_hour",
            F.hour("local_start_time"),
        )
        .withColumn(
            "day_of_week",
            F.dayofweek("local_start_time"),
        )
        .withColumn(
            "is_weekend",
            F.col("day_of_week").isin(1, 7),
        )
    )

    # Deterministic trip identifier
    trips = trips.withColumn(
        "trip_id",
        F.sha2(
            F.concat_ws(
                "|",
                "origin_stay_id",
                "destination_stay_id",
            ),
            256,
        ),
    )

    return trips.select(
        "trip_id",
        "device_id",
        "origin_stay_id",
        "destination_stay_id",
        "origin_zone_id",
        "destination_zone_id",
        "origin_latitude",
        "origin_longitude",
        "destination_latitude",
        "destination_longitude",
        "start_time",
        "end_time",
        "duration_min",
        "distance_km",
        "speed_kmh",
        "origin_stay_minutes",
        "destination_stay_minutes",
        "trip_date",
        "departure_hour",
        "day_of_week",
        "is_weekend",
    )