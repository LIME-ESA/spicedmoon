#!/usr/bin/env python3
"""Generate the expected-values CSV used by ``test_expected_values.py``."""

import argparse
import csv
import os
import tempfile
from pathlib import Path

import spicedmoon as spm

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KERNELS_PATH = Path(os.environ.get("SPICEDMOON_KERNELS", REPO_ROOT / "kernels"))
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "assets" / "expected_values.csv"

STATIONS = {
    "Valladolid": (41.6636, -4.70583, 705.0),
    "Izaña": (28.309283, -16.499143, 2373.0),
    "Oxford": (51.759, -1.256, 87.0),
    "Buenos Aires": (-34.6037, -58.3816, 25.0),
    "Sydney": (-33.8688, 151.2093, 58.0),
}

TIMES = [
    "2022-01-17 00:00:00",
    "2022-03-09 14:33:01",
    "2022-06-15 06:00:00",
    "2022-09-21 18:00:00",
    "2022-12-01 12:00:00",
]

OUTPUT_FIELDS = [
    "dist_sun_moon_au",
    "dist_sun_moon_km",
    "dist_obs_moon",
    "lon_sun_rad",
    "lat_sun_rad",
    "lat_obs",
    "lon_obs",
    "mpa_deg",
    "azimuth",
    "zenith",
]

FIELDS = [
    "station",
    "lat",
    "lon",
    "altitude_m",
    "utc_time",
    *OUTPUT_FIELDS,
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"CSV output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--kernels",
        type=Path,
        default=DEFAULT_KERNELS_PATH,
        help=f"SPICE kernels directory (default: {DEFAULT_KERNELS_PATH})",
    )
    args = parser.parse_args()

    rows = []
    with tempfile.TemporaryDirectory() as tmp_path:
        for station, (lat, lon, alt) in STATIONS.items():
            moon_datas = spm.get_moon_datas(
                lat,
                lon,
                alt,
                TIMES,
                str(args.kernels),
                custom_kernel_path=tmp_path,
            )
            for utc_time, md in zip(TIMES, moon_datas):
                row = {
                    "station": station,
                    "lat": lat,
                    "lon": lon,
                    "altitude_m": alt,
                    "utc_time": utc_time,
                }
                row.update({field: getattr(md, field) for field in OUTPUT_FIELDS})
                rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
