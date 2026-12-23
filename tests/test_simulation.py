
import numpy as np
import pandas as pd
import pytest

from src.simulation.geography import (
    get_zones,
    haversine_distance_m,
    offset_coordinates,
)

from src.simulation.cell_towers import (
    generate_cell_towers,
)


def test_zone_count():
    assert len(get_zones()) == 10


def test_zone_ids_are_unique():
    assert get_zones()["zone_id"].is_unique


def test_haversine_same_point():
    distance = haversine_distance_m(
        49.6116, 6.1319,
        49.6116, 6.1319,
    )

    assert distance == pytest.approx(0)


def test_coordinate_offset():
    lat, lon = offset_coordinates(
        49.6116, 6.1319, 800, 0
    )

    distance = haversine_distance_m(
        49.6116, 6.1319, lat, lon
    )

    assert distance == pytest.approx(800, abs=1)


def test_tower_count():
    towers = generate_cell_towers()
    assert len(towers) == 100


def test_unique_cell_ids():
    towers = generate_cell_towers()
    assert towers["cell_id"].is_unique


def test_coverage_radius():
    towers = generate_cell_towers()
    assert (towers["coverage_radius_m"] == 800).all()


def test_reproducibility():
    first = generate_cell_towers(seed=42)
    second = generate_cell_towers(seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_tower_dispersion():
    towers = generate_cell_towers()

    merged = towers.merge(
        get_zones(),
        on="zone_id",
        suffixes=("_tower", "_zone"),
    )

    distances = haversine_distance_m(
        merged["latitude_tower"],
        merged["longitude_tower"],
        merged["latitude_zone"],
        merged["longitude_zone"],
    )

    assert np.all(distances <= 2001)


from src.simulation.population import generate_population
from src.simulation.trajectories import generate_trips


def test_population_size():
    population = generate_population(size=100)
    assert len(population) == 100


def test_unique_device_ids():
    population = generate_population()
    assert population["device_id"].is_unique


def test_population_reproducibility():
    pd.testing.assert_frame_equal(
        generate_population(seed=42),
        generate_population(seed=42),
    )


def test_valid_home_zones():
    population = generate_population()
    valid_zones = set(get_zones()["zone_id"])

    assert set(population["home_zone_id"]).issubset(
        valid_zones
    )


def test_trip_duration():
    trips = generate_trips(generate_population())

    assert (trips["duration_min"] > 0).all()
    assert (trips["end_time"] > trips["start_time"]).all()


def test_trip_distance():
    trips = generate_trips(generate_population())

    assert (trips["distance_km"] > 0).all()


def test_trip_labels():
    trips = generate_trips(generate_population())

    valid_labels = {
        "commute",
        "shopping",
        "leisure",
        "other",
    }

    assert set(trips["trip_type"]).issubset(valid_labels)


def test_no_overlapping_trips():
    trips = generate_trips(generate_population())

    trips = trips.sort_values(
        ["device_id", "start_time"]
    )

    previous_end = trips.groupby(
        "device_id"
    )["end_time"].shift()

    valid = (
        previous_end.isna()
        | (trips["start_time"] >= previous_end)
    )

    assert valid.all()


def test_trip_continuity():
    trips = generate_trips(generate_population())

    trips = trips.sort_values(
        ["device_id", "start_time"]
    )

    previous_destination = trips.groupby(
        "device_id"
    )["destination_zone_id"].shift()

    valid = (
        previous_destination.isna()
        | (
            trips["origin_zone_id"]
            == previous_destination
        )
    )

    assert valid.all()


def test_trip_reproducibility():
    population = generate_population()

    pd.testing.assert_frame_equal(
        generate_trips(population, seed=43),
        generate_trips(population, seed=43),
    )
