
import numpy as np
import pandas as pd

from src.simulation.geography import (
    get_zones,
    haversine_distance_m,
)


PROFILE_PROBABILITIES = {
    "low": {"shopping": 0.10, "leisure": 0.10},
    "medium": {"shopping": 0.30, "leisure": 0.25},
    "high": {"shopping": 0.60, "leisure": 0.50},
}


def generate_trips(
    population: pd.DataFrame,
    start_date: str = "2026-09-01",
    days: int = 7,
    seed: int = 43,
    timezone: str = "Europe/Luxembourg",
) -> pd.DataFrame:
    """Generate synthetic ground-truth mobility trips."""

    rng = np.random.default_rng(seed)
    zones = get_zones().set_index("zone_id")

    dates = pd.date_range(
        start=start_date,
        periods=days,
        freq="D",
        tz=timezone,
    )

    records = []

    def add_trip(
        device_id,
        origin,
        destination,
        start_time,
        trip_type,
    ):
        origin_zone = zones.loc[origin]
        destination_zone = zones.loc[destination]

        distance_km = float(
            haversine_distance_m(
                origin_zone.latitude,
                origin_zone.longitude,
                destination_zone.latitude,
                destination_zone.longitude,
            ) / 1000
        )

        speed_kmh = float(rng.uniform(20, 60))

        duration_min = max(
            5,
            int(distance_km / speed_kmh * 60),
        )

        end_time = start_time + pd.Timedelta(
            minutes=duration_min
        )

        records.append({
            "trip_id": f"TRIP_{len(records):08d}",
            "device_id": device_id,
            "origin_zone_id": origin,
            "destination_zone_id": destination,
            "start_time": start_time,
            "end_time": end_time,
            "distance_km": round(distance_km, 3),
            "duration_min": duration_min,
            "trip_type": trip_type,
        })

        return end_time

    for person in population.itertuples(index=False):

        home = person.home_zone_id

        probabilities = PROFILE_PROBABILITIES[
            person.mobility_profile
        ]

        for day in dates:

            available_from = day + pd.Timedelta(hours=8)

            # Weekday commuting
            if person.is_employed and day.weekday() < 5:

                departure = day + pd.Timedelta(
                    hours=int(person.departure_hour),
                    minutes=int(rng.integers(0, 60)),
                )

                arrival = add_trip(
                    person.device_id,
                    home,
                    person.work_zone_id,
                    departure,
                    "commute",
                )

                return_time = arrival + pd.Timedelta(
                    hours=int(person.work_duration_hours)
                )

                available_from = add_trip(
                    person.device_id,
                    person.work_zone_id,
                    home,
                    return_time,
                    "commute",
                )

            # Optional daily activities
            activities = [
                ("shopping", probabilities["shopping"]),
                ("leisure", probabilities["leisure"]),
                ("other", 0.15),
            ]

            for trip_type, probability in activities:

                if rng.random() >= probability:
                    continue

                if trip_type == "shopping":
                    candidates = zones[
                        zones["zone_type"].isin(
                            ["commercial", "mixed"]
                        )
                    ].index.tolist()

                elif trip_type == "leisure":
                    candidates = zones[
                        zones["zone_type"].isin(
                            ["mixed", "commercial", "residential"]
                        )
                    ].index.tolist()

                else:
                    candidates = zones.index.tolist()

                candidates = [
                    zone for zone in candidates
                    if zone != home
                ]

                destination = str(rng.choice(candidates))

                departure = max(
                    available_from + pd.Timedelta(minutes=30),
                    day + pd.Timedelta(hours=10),
                )

                # Avoid starting late-night activities
                if departure.hour >= 20 or departure.date() != day.date():
                    break

                arrival = add_trip(
                    person.device_id,
                    home,
                    destination,
                    departure,
                    trip_type,
                )

                stay_minutes = int(rng.integers(20, 90))

                available_from = add_trip(
                    person.device_id,
                    destination,
                    home,
                    arrival + pd.Timedelta(
                        minutes=stay_minutes
                    ),
                    trip_type,
                )

    trips = pd.DataFrame(records)

    return trips.sort_values(
        ["device_id", "start_time"]
    ).reset_index(drop=True)


if __name__ == "__main__":

    population = pd.read_parquet(
        "data/synthetic/population.parquet"
    )

    trips = generate_trips(population)

    print(trips.head(10))
    print(trips["trip_type"].value_counts())
    print(f"Generated trips: {len(trips)}")

    trips.to_parquet(
        "data/synthetic/ground_truth_trips.parquet",
        index=False,
    )
