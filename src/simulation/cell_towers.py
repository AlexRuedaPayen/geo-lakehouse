
import numpy as np
import pandas as pd

from src.simulation.geography import (
    get_zones,
    offset_coordinates,
)


def generate_cell_towers(
    towers_per_zone: int = 10,
    dispersion_radius_m: float = 2000,
    coverage_radius_m: int = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic telecom infrastructure."""

    rng = np.random.default_rng(seed)
    zones = get_zones()

    records = []

    for zone in zones.itertuples(index=False):

        for i in range(towers_per_zone):

            angle = rng.uniform(0, 2 * np.pi)

            radius = (
                dispersion_radius_m
                * np.sqrt(rng.random())
            )

            east_m = radius * np.cos(angle)
            north_m = radius * np.sin(angle)

            latitude, longitude = offset_coordinates(
                zone.latitude,
                zone.longitude,
                east_m,
                north_m,
            )

            records.append({
                "cell_id": f"CELL_{zone.zone_id}_{i:03d}",
                "zone_id": zone.zone_id,
                "latitude": float(latitude),
                "longitude": float(longitude),
                "coverage_radius_m": coverage_radius_m,
                "technology": str(
                    rng.choice(
                        ["4G", "5G"],
                        p=[0.7, 0.3],
                    )
                ),
            })

    return pd.DataFrame(records)


if __name__ == "__main__":

    towers = generate_cell_towers()

    print(towers.head(10))
    print(f"Generated towers: {len(towers)}")

    towers.to_parquet(
        "data/reference/cell_towers.parquet",
        index=False,
    )
