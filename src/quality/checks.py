
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

def validate_events(
    df: DataFrame,
    max_accuracy_m: int = 800,
) -> DataFrame:
    """Attach a validation error to invalid events."""

    return df.withColumn(
        "_quality_error",

        F.when(
            F.col("event_id").isNull()
            | (F.trim(F.col("event_id")) == ""),
            "MISSING_EVENT_ID",
        )

        .when(
            F.col("device_id").isNull()
            | (F.trim(F.col("device_id")) == ""),
            "MISSING_DEVICE_ID",
        )

        .when(
            F.col("timestamp").isNull(),
            "INVALID_TIMESTAMP",
        )

        .when(
            F.col("cell_id").isNull()
            | (F.trim(F.col("cell_id")) == ""),
            "MISSING_CELL_ID",
        )

        .when(
            F.col("latitude").isNull()
            | F.isnan("latitude")
            | ~F.col("latitude").between(-90, 90),
            "INVALID_LATITUDE",
        )

        .when(
            F.col("longitude").isNull()
            | F.isnan("longitude")
            | ~F.col("longitude").between(-180, 180),
            "INVALID_LONGITUDE",
        )

        .when(
            F.col("accuracy_m").isNull()
            | ~F.col("accuracy_m").between(
                0, max_accuracy_m
            ),
            "INVALID_ACCURACY",
        )

        .when(
            F.col("event_type").isNull()
            | ~F.col("event_type").isin(
                "data",
                "call",
                "network_update",
            ),
            "INVALID_EVENT_TYPE",
        )

        .otherwise(F.lit(None).cast("string"))
    )