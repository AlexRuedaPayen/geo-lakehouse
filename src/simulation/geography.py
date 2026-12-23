
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


EARTH_RADIUS_M = 6_371_000


@dataclass(frozen=True)
class MobilityZone:
    zone_id: str
    name: str
    latitude: float
    longitude: float
    zone_type: str


ZONES = [
    MobilityZone("Z001", "Luxembourg Centre", 49.6116, 6.1319, "mixed"),
    MobilityZone("Z002", "Kirchberg", 49.6320, 6.1650, "employment"),
    MobilityZone("Z003", "Esch-sur-Alzette", 49.4958, 5.9806, "residential"),
    MobilityZone("Z004", "Belval", 49.5020, 5.9460, "employment"),
    MobilityZone("Z005", "Differdange", 49.5242, 5.8914, "residential"),
    MobilityZone("Z006", "Dudelange", 49.4806, 6.0875, "residential"),
    MobilityZone("Z007", "Mersch", 49.7489, 6.1061, "residential"),
    MobilityZone("Z008", "Ettelbruck", 49.8475, 6.1042, "mixed"),
    MobilityZone("Z009", "Cloche d'Or", 49.5815, 6.1175, "employment"),
    MobilityZone("Z010", "Bertrange", 49.6111, 6.0500, "commercial"),
]


def get_zones() -> pd.DataFrame:
    """Return the synthetic geographic reference."""
    return pd.DataFrame([asdict(zone) for zone in ZONES])


def haversine_distance_m(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in meters."""
    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def offset_coordinates(latitude, longitude, east_m, north_m):
    """Apply a local displacement expressed in meters."""
    new_latitude = latitude + np.degrees(
        north_m / EARTH_RADIUS_M
    )

    new_longitude = longitude + np.degrees(
        east_m / (
            EARTH_RADIUS_M * np.cos(np.radians(latitude))
        )
    )

    return new_latitude, new_longitude


if __name__ == "__main__":
    print(get_zones().to_string(index=False))
