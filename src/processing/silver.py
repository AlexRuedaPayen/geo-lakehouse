
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

from pyspark.sql import functions as F

from src.processing.spark_session import (
    create_spark_session,
)
from src.processing.schemas import BRONZE_EVENT_SCHEMA
from src.quality.checks import validate_events

logger = logging.getLogger(__name__)

def process_silver(
    batch_id: str,
    config_path: str = "configs/pipeline.json",
):

    started_at = perf_counter()

    config = json.loads(
        Path(config_path).read_text(encoding="utf-8")
    )

    bronze_path = (
        Path(config["storage"]["bronze_path"])
        / "telecom_events"
        / f"batch_id={batch_id}"
    )

    silver_path = Path(
        config["storage"]["silver_path"]
    )

    manifest = json.loads(
        (bronze_path / "_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    if manifest["status"] != "success":
        raise RuntimeError("Bronze batch is not complete")

    spark = create_spark_session(
        app_name="GeoLakehouse-Silver",
        master=config["spark"]["master"],
        config_path=config_path,
    )

    try:

        # 1. Read Bronze batch
        parquet_files = [
            path.resolve().as_posix()
            for path in sorted(bronze_path.glob("*.parquet"))
        ]

        if not parquet_files:
            raise FileNotFoundError(
                f"No parquet files found in {bronze_path}"
            )

        logger.info(
            "Reading %s Bronze parquet files",
            len(parquet_files),
        )

        raw = (
            spark.read
            .schema(BRONZE_EVENT_SCHEMA)
            .parquet(*parquet_files)
        )

        raw_count = raw.count()

        if raw_count != manifest["record_count"]:
            raise RuntimeError("Bronze record count mismatch")

        # 2. Normalize timestamps
        normalized = raw.withColumn(
            "timestamp",
            F.try_to_timestamp("timestamp"),
        )

        # 3. Load cell tower reference
        towers = (
            spark.read.parquet(
                "data/reference/cell_towers.parquet"
            )
            .select(
                "cell_id",
                F.col("zone_id").alias("cell_zone_id"),
                F.col("latitude").alias("cell_latitude"),
                F.col("longitude").alias("cell_longitude"),
                "technology",
            )
        )

        # 4. Validate events
        validated = validate_events(
            normalized,
            max_accuracy_m=config["quality"][
                "max_accuracy_m"
            ],
        )

        # 5. Enrich using a broadcast join
        enriched = validated.join(
            F.broadcast(towers),
            on="cell_id",
            how="left",
        )

        enriched = enriched.withColumn(
            "_quality_error",
            F.when(
                F.col("_quality_error").isNull()
                & F.col("cell_zone_id").isNull(),
                "UNKNOWN_CELL_ID",
            ).otherwise(F.col("_quality_error")),
        ).cache()

        # 6. Separate valid and invalid records
        invalid = enriched.filter(
            F.col("_quality_error").isNotNull()
        )

        valid = enriched.filter(
            F.col("_quality_error").isNull()
        )

        invalid_count = invalid.count()
        valid_count = valid.count()

        # 7. Deduplicate valid events
        clean = (
            valid.dropDuplicates(["event_id"])
            .drop("_quality_error")
            .withColumn(
                "event_date",
                F.to_date("timestamp"),
            )
            .cache()
        )

        clean_count = clean.count()

        duplicate_count = valid_count - clean_count

        # 8. Validate record reconciliation
        if raw_count != (
            clean_count + invalid_count + duplicate_count
        ):
            raise RuntimeError("Record reconciliation failed")

        # 9. Write Silver dataset
        output_path = (
            silver_path
            / "telecom_events"
            / f"batch_id={batch_id}"
        )

        (
            clean.write
            .mode("overwrite")
            .partitionBy("event_date")
            .parquet(str(output_path))
        )

        # 10. Write quarantined records
        quarantine_path = (
            silver_path
            / "quarantine"
            / f"batch_id={batch_id}"
        )

        (
            invalid.write
            .mode("overwrite")
            .parquet(str(quarantine_path))
        )

        # 11. Collect quality metrics
        metrics = {
            "batch_id": batch_id,
            "processed_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "bronze_records": raw_count,
            "silver_records": clean_count,
            "invalid_records": invalid_count,
            "duplicates_removed": duplicate_count,
            "duplicate_ratio": round(
                duplicate_count / max(raw_count, 1),
                6,
            ),
            "valid_ratio": round(
                clean_count / max(raw_count, 1),
                6,
            ),
            "duration_seconds": round(
                perf_counter() - started_at,
                2,
            ),
            "status": "success",
        }

        metrics_path = (
            silver_path
            / "metrics"
            / f"{batch_id}.json"
        )

        metrics_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        metrics_path.write_text(
            json.dumps(metrics, indent=4),
            encoding="utf-8",
        )

        logger.info(
            "Silver processing completed:\n%s",
            json.dumps(metrics, indent=4),
        )

        clean.show(5, truncate=False)

        clean.unpersist()
        enriched.unpersist()

        return metrics

    finally:
        spark.stop()

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-id",
        required=True,
    )

    args = parser.parse_args()

    process_silver(batch_id=args.batch_id)