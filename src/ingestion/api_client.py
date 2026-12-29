
import logging
import time
from typing import Iterator

import httpx

logger = logging.getLogger(__name__)

class TelecomAPIClient:

    def __init__(
        self,
        base_url: str,
        timeout_seconds: int = 30,
        max_retries: int = 3,
        retry_backoff_seconds: int = 2,
    ):
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

        self.client = httpx.Client(
            base_url=base_url,
            timeout=timeout_seconds,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.client.close()

    def get(self, endpoint: str, params=None) -> dict:

        for attempt in range(self.max_retries + 1):

            try:
                response = self.client.get(
                    endpoint,
                    params=params,
                )

                response.raise_for_status()

                return response.json()

            except httpx.HTTPStatusError as exc:

                status = exc.response.status_code

                if status not in {
                    429, 500, 502, 503, 504
                }:
                    raise

                if attempt == self.max_retries:
                    raise

            except httpx.TransportError:

                if attempt == self.max_retries:
                    raise

            delay = (
                self.retry_backoff_seconds * 2 ** attempt
            )

            logger.warning(
                "Request failed: %s. Retry in %s seconds",
                endpoint,
                delay,
            )

            time.sleep(delay)

        raise RuntimeError("Unexpected retry failure")

    def get_metadata(self) -> dict:
        return self.get("/v1/metadata")

    def get_cell_towers(self) -> list[dict]:
        return self.get("/v1/cell-towers")["data"]

    def iter_event_pages(
        self,
        page_size: int = 10000,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> Iterator[list[dict]]:

        offset = 0

        while True:

            params = {
                "offset": offset,
                "limit": page_size,
            }

            if start_time:
                params["start_time"] = start_time

            if end_time:
                params["end_time"] = end_time

            page = self.get(
                "/v1/events",
                params=params,
            )

            records = page["data"]

            logger.info(
                "Fetched offset=%s, count=%s, total=%s",
                offset,
                len(records),
                page["total"],
            )

            if records:
                yield records

            next_offset = page["next_offset"]

            if next_offset is None:
                break

            if next_offset <= offset:
                raise RuntimeError(
                    "Invalid pagination offset"
                )

            offset = next_offset