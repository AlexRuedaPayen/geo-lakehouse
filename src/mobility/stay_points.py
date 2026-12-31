
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

def detect_stay_points(
    events: DataFrame,
    min_duration_minutes: int = 20,
    max_gap_minutes: int = 20,
    min_observations: int = 4,
) -> DataFrame:
    """
    Detect candidate stay points from cleaned telecom events.

    Consecutive observations within the same cell zone
    are grouped into temporal segments.
    """

    window = (
        Window
        .partitionBy("device_id")
        .orderBy("timestamp", "event_id")
    )

    # 1. Retrieve previous observation
    events = (
        events
        .withColumn(
            "previous_zone",
            F.lag("cell_zone_id").over(window),
        )
        .withColumn(
            "previous_timestamp",
            F.lag("timestamp").over(window),
        )
        .withColumn(
            "gap_minutes",
            (
                F.col("timestamp").cast("long")
                - F.col("previous_timestamp").cast("long")
            ) / 60.0,
        )
    )

    # 2. Identify new temporal segments
    events = events.withColumn(
        "new_segment",
        F.when(
            F.col("previous_timestamp").isNull()
            | (
                F.col("cell_zone_id")
                != F.col("previous_zone")
            )
            | (
                F.col("gap_minutes")
                > max_gap_minutes
            ),
            1,
        ).otherwise(0),
    )

    # 3. Generate segment identifiers
    cumulative_window = window.rowsBetween(
        Window.unboundedPreceding,
        Window.currentRow,
    )

    events = events.withColumn(
        "segment_id",
        F.sum("new_segment").over(cumulative_window),
    )

    # 4. Aggregate observations into candidate stays
    stays = (
        events
        .groupBy(
            "device_id",
            "segment_id",
            "cell_zone_id",
        )
        .agg(
            F.min("timestamp").alias("arrival_time"),
            F.max("timestamp").alias("departure_time"),
            F.avg("latitude").alias("latitude"),
            F.avg("longitude").alias("longitude"),
            F.count("*").alias("observation_count"),
            F.countDistinct("cell_id").alias("cell_count"),
            F.avg("accuracy_m").alias("mean_accuracy_m"),
        )
        .withColumn(
            "duration_minutes",
            (
                F.col("departure_time").cast("long")
                - F.col("arrival_time").cast("long")
            ) / 60.0,
        )
    )

    # 5. Retain sufficiently long and supported stays
    stays = stays.filter(
        (F.col("duration_minutes") >= min_duration_minutes)
        & (
            F.col("observation_count")
            >= min_observations
        )
    )

    # 6. Generate deterministic stay identifiers
    stays = stays.withColumn(
        "stay_id",
        F.sha2(
            F.concat_ws(
                "|",
                F.col("device_id"),
                F.col("cell_zone_id"),
                F.col("arrival_time").cast("string"),
            ),
            256,
        ),
    )

    return stays.select(
        "stay_id",
        "device_id",
        F.col("cell_zone_id").alias("zone_id"),
        "arrival_time",
        "departure_time",
        "duration_minutes",
        "latitude",
        "longitude",
        "observation_count",
        "cell_count",
        "mean_accuracy_m",
    )