
import numpy as np
import pandas as pd

from src.simulation.geography import (
    get_zones,
    haversine_distance_m,
    offset_coordinates,
)

def generate_telecom_events(
    population: pd.DataFrame,
    trips: pd.DataFrame,
    towers: pd.DataFrame,
    start_date: str = "2026-09-01",
    days: int = 7,
    interval_minutes: int = 5,
    accuracy_m: int = 800,
    missing_probability: float = 0.05,
    duplicate_probability: float = 0.01,
    timezone: str = "Europe/Luxembourg",
    seed: int = 45,
) -> pd.DataFrame:
    """Generate imperfect synthetic telecom observations."""

    if days <= 0 or interval_minutes <= 0:
        raise ValueError("Invalid simulation duration")

    if accuracy_m < 0:
        raise ValueError("Accuracy must be non-negative")

    if not 0 <= missing_probability <= 1:
        raise ValueError("Invalid missing probability")

    if not 0 <= duplicate_probability <= 1:
        raise ValueError("Invalid duplicate probability")

    if towers.empty:
        raise ValueError("At least one cell tower is required")

    rng = np.random.default_rng(seed)

    zones = get_zones().set_index("zone_id")

    start = pd.Timestamp(start_date, tz=timezone)
    end = start + pd.DateOffset(days=days)

    timestamps = pd.date_range(
        start=start,
        end=end,
        freq=f"{interval_minutes}min",
        inclusive="left",
    )

    tower_latitudes = towers["latitude"].to_numpy()
    tower_longitudes = towers["longitude"].to_numpy()
    tower_ids = towers["cell_id"].to_numpy()

    grouped_trips = {
        device_id: group.sort_values("start_time")
        for device_id, group in trips.groupby("device_id")
    }

    frames = []

    for person in population.itertuples(index=False):

        home = zones.loc[person.home_zone_id]

        # Initially, the person is at home.
        true_latitudes = np.full(
            len(timestamps),
            home.latitude,
            dtype=float,
        )

        true_longitudes = np.full(
            len(timestamps),
            home.longitude,
            dtype=float,
        )

        person_trips = grouped_trips.get(person.device_id)

        if person_trips is not None:

            for trip in person_trips.itertuples(index=False):

                origin = zones.loc[trip.origin_zone_id]
                destination = zones.loc[
                    trip.destination_zone_id
                ]

                moving = (
                    (timestamps >= trip.start_time)
                    & (timestamps < trip.end_time)
                )

                arrived = timestamps >= trip.end_time

                duration = (
                    trip.end_time - trip.start_time
                ).total_seconds()

                progress = (
                    timestamps[moving] - trip.start_time
                ).total_seconds().to_numpy() / duration

                # Linear interpolation during movement.
                true_latitudes[moving] = (
                    origin.latitude
                    + progress * (
                        destination.latitude - origin.latitude
                    )
                )

                true_longitudes[moving] = (
                    origin.longitude
                    + progress * (
                        destination.longitude - origin.longitude
                    )
                )

                # Remain at destination until next departure.
                true_latitudes[arrived] = destination.latitude
                true_longitudes[arrived] = destination.longitude

        # Associate observations with the nearest tower.
        distances = haversine_distance_m(
            true_latitudes[:, None],
            true_longitudes[:, None],
            tower_latitudes[None, :],
            tower_longitudes[None, :],
        )

        nearest_towers = np.argmin(distances, axis=1)

        # Generate spatial uncertainty.
        angles = rng.uniform(
            0, 2 * np.pi, len(timestamps)
        )

        radii = accuracy_m * np.sqrt(
            rng.random(len(timestamps))
        )

        east_m = radii * np.cos(angles)
        north_m = radii * np.sin(angles)

        observed_latitudes, observed_longitudes = (
            offset_coordinates(
                true_latitudes,
                true_longitudes,
                east_m,
                north_m,
            )
        )

        frame = pd.DataFrame({
            "event_id": [
                f"EVT_{person.device_id}_{i:06d}"
                for i in range(len(timestamps))
            ],
            "device_id": person.device_id,
            "timestamp": timestamps.tz_convert("UTC"),
            "cell_id": tower_ids[nearest_towers],
            "latitude": observed_latitudes,
            "longitude": observed_longitudes,
            "accuracy_m": accuracy_m,
            "event_type": rng.choice(
                ["data", "call", "network_update"],
                size=len(timestamps),
                p=[0.70, 0.10, 0.20],
            ),
        })

        # Randomly remove observations.
        keep = (
            rng.random(len(frame))
            >= missing_probability
        )

        frame = frame.loc[keep].copy()

        # Inject exact duplicates for data-quality testing.
        duplicate_mask = (
            rng.random(len(frame))
            < duplicate_probability
        )

        duplicates = frame.loc[duplicate_mask].copy()

        frame = pd.concat(
            [frame, duplicates],
            ignore_index=True,
        )

        frames.append(frame)

    if not frames:
        raise ValueError("Population must not be empty")

    events = pd.concat(frames, ignore_index=True)

    return events.sort_values(
        ["timestamp", "device_id", "event_id"]
    ).reset_index(drop=True)