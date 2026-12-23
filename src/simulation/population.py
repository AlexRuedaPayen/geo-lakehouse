
import numpy as np
import pandas as pd

from src.simulation.geography import get_zones


def generate_population(
    size: int = 100,
    seed: int = 42,
    employment_probability: float = 0.75,
    mobility_profiles: dict | None = None,
) -> pd.DataFrame:
    """Generate reproducible synthetic mobility profiles."""

    if size <= 0:
        raise ValueError("Population size must be positive")

    rng = np.random.default_rng(seed)
    zones = get_zones()

    profiles = mobility_profiles or {
        "low": 0.2,
        "medium": 0.6,
        "high": 0.2,
    }

    residential_zones = zones.loc[
        zones["zone_type"].isin(["residential", "mixed"]),
        "zone_id",
    ].tolist()

    employment_zones = zones.loc[
        zones["zone_type"].isin(["employment", "mixed"]),
        "zone_id",
    ].tolist()

    records = []

    for i in range(size):

        home_zone = str(rng.choice(residential_zones))

        employed = bool(
            rng.random() < employment_probability
        )

        work_candidates = [
            zone for zone in employment_zones
            if zone != home_zone
        ]

        work_zone = (
            str(rng.choice(work_candidates))
            if employed else None
        )

        records.append({
            "device_id": f"DEV_{i:06d}",
            "home_zone_id": home_zone,
            "work_zone_id": work_zone,
            "is_employed": employed,
            "departure_hour": (
                int(rng.integers(6, 10))
                if employed else None
            ),
            "work_duration_hours": (
                int(rng.integers(7, 9))
                if employed else None
            ),
            "mobility_profile": str(
                rng.choice(
                    list(profiles.keys()),
                    p=list(profiles.values()),
                )
            ),
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    population = generate_population()

    print(population.head(10))
    print(population["mobility_profile"].value_counts())

    population.to_parquet(
        "data/synthetic/population.parquet",
        index=False,
    )
