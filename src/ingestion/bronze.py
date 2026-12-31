
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.ingestion.api_client import TelecomAPIClient

logger = logging.getLogger(__name__)

def ingest_bronze(
    config_path: str = "configs/pipeline.json",
):

    config = json.loads(
        Path(config_path).read_text(encoding="utf-8")
    )

    api_config = config["api"]

    bronze_path = Path(
        config["storage"]["bronze_path"]
    )

    ingested_at = datetime.now(timezone.utc)

    batch_id = uuid4().hex

    batch_path = (
        bronze_path
        / "telecom_events"
        / f"batch_id={batch_id}"
    )

    staging_path = (
        bronze_path
        / "_staging"
        / batch_id
    )

    staging_path.mkdir(parents=True, exist_ok=False)

    total_records = 0
    total_pages = 0

    try:

        with TelecomAPIClient(
            base_url=api_config["base_url"],
            timeout_seconds=api_config["timeout_seconds"],
            max_retries=api_config["max_retries"],
            retry_backoff_seconds=api_config[
                "retry_backoff_seconds"
            ],
        ) as client:

            metadata = client.get_metadata()

            for page_number, records in enumerate(
                client.iter_event_pages(
                    page_size=api_config["page_size"]
                )
            ):

                frame = pd.DataFrame(records)

                frame["_ingested_at"] = ingested_at
                frame["_batch_id"] = batch_id
                frame["_source"] = "mock-telecom-api"

                output_file = (
                    staging_path
                    / f"part-{page_number:05d}.parquet"
                )

                frame.to_parquet(
                    output_file,
                    index=False,
                )

                total_records += len(frame)
                total_pages += 1

                logger.info(
                    "Written page %s: %s records",
                    page_number,
                    len(frame),
                )

        expected_records = metadata["event_count"]

        if total_records != expected_records:
            raise RuntimeError(
                f"Expected {expected_records} records, "
                f"received {total_records}"
            )

        manifest = {
            "batch_id": batch_id,
            "ingested_at": ingested_at.isoformat(),
            "source": "mock-telecom-api",
            "schema_version": metadata["schema_version"],
            "record_count": total_records,
            "page_count": total_pages,
            "status": "success",
        }

        (staging_path / "_manifest.json").write_text(
            json.dumps(manifest, indent=4),
            encoding="utf-8",
        )

        batch_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        staging_path.rename(batch_path)

        logger.info(
            "Bronze ingestion completed: %s",
            manifest,
        )

        return manifest

    except Exception:

        logger.exception("Bronze ingestion failed")

        shutil.rmtree(
            staging_path,
            ignore_errors=True,
        )

        raise

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    ingest_bronze()