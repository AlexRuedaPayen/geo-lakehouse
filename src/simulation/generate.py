
import json
from pathlib import Path

from src.simulation.geography import get_zones
from src.simulation.cell_towers import generate_cell_towers
from src.simulation.population import generate_population
from src.simulation.trajectories import generate_trips


def main():

    config = json.loads(
        Path("configs/simulation.json").read_text(
            encoding="utf-8"
        )
    )

    reference_dir = Path("data/reference")
    synthetic_dir = Path("data/synthetic")

    reference_dir.mkdir(parents=True, exist_ok=True)
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    zones = get_zones()

    towers = generate_cell_towers(
        towers_per_zone=config["towers_per_zone"],
        dispersion_radius_m=config[
            "tower_dispersion_radius_m"
        ],
        seed=config["seed"],
    )

    population = generate_population(
        size=config["population_size"],
        seed=config["seed"] + 1,
        employment_probability=config[
            "employment_probability"
        ],
        mobility_profiles=config["mobility_profiles"],
    )

    trips = generate_trips(
        population=population,
        start_date=config["start_date"],
        days=config["simulation_days"],
        seed=config["seed"] + 2,
        timezone=config["timezone"],
    )

    datasets = {
        reference_dir / "mobility_zones.parquet": zones,
        reference_dir / "cell_towers.parquet": towers,
        synthetic_dir / "population.parquet": population,
        synthetic_dir / "ground_truth_trips.parquet": trips,
    }

    for path, dataframe in datasets.items():

        dataframe.to_parquet(path, index=False)

        print(
            f"[OK] {path}: "
            f"{len(dataframe):,} records"
        )


if __name__ == "__main__":
    main()
