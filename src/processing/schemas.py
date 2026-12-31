
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    LongType,
    TimestampType,
)

BRONZE_EVENT_SCHEMA = StructType([
    StructField("event_id", StringType(), True),
    StructField("device_id", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("cell_id", StringType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True),
    StructField("accuracy_m", LongType(), True),
    StructField("event_type", StringType(), True),
    StructField("_ingested_at", TimestampType(), True),
    StructField("_batch_id", StringType(), True),
    StructField("_source", StringType(), True),
])