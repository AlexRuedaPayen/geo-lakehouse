
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, Query, HTTPException

DATA_DIR = Path("data")

datasets = {}

@asynccontextmanager
async def lifespan(app: FastAPI):

    datasets["events"] = pd.read_parquet(
        DATA_DIR / "synthetic/telecom_events.parquet"
    )

    datasets["towers"] = pd.read_parquet(
        DATA_DIR / "reference/cell_towers.parquet"
    )

    yield

    datasets.clear()

app = FastAPI(
    title="Geo-Lakehouse Telecom API",
    description="Synthetic Luxembourg mobility data provider",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "mock-telecom-api",
    }

@app.get("/v1/events")
def get_events(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=1000, ge=1, le=10000),
    start_time: str | None = None,
    end_time: str | None = None,
):

    events = datasets["events"]

    try:
        if start_time:
            start = pd.to_datetime(start_time, utc=True)
            events = events[events["timestamp"] >= start]

        if end_time:
            end = pd.to_datetime(end_time, utc=True)
            events = events[events["timestamp"] < end]

    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid timestamp format",
        )

    total = len(events)

    page = events.iloc[offset:offset + limit].copy()

    page["timestamp"] = page["timestamp"].map(
        lambda value: value.isoformat()
    )

    next_offset = (
        offset + limit
        if offset + limit < total
        else None
    )

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "count": len(page),
        "next_offset": next_offset,
        "data": page.to_dict(orient="records"),
    }

@app.get("/v1/cell-towers")
def get_cell_towers():

    towers = datasets["towers"]

    return {
        "count": len(towers),
        "data": towers.to_dict(orient="records"),
    }

@app.get("/v1/metadata")
def get_metadata():

    events = datasets["events"]

    return {
        "dataset": "synthetic_telecom_events",
        "country": "Luxembourg",
        "synthetic": True,
        "schema_version": "1.0.0",
        "event_count": len(events),
        "device_count": int(
            events["device_id"].nunique()
        ),
        "start_time": (
            events["timestamp"].min().isoformat()
            if not events.empty else None
        ),
        "end_time": (
            events["timestamp"].max().isoformat()
            if not events.empty else None
        ),
    }