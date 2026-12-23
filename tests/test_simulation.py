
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
