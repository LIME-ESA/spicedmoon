"""
Compare spicedmoon results against PyEphem for several stations and UTC times.

Each station is configured in an ephem.Observer with its latitude, longitude
and elevation, and with pressure set to zero to disable atmospheric refraction.
ephem.Moon(observer) then provides topocentric azimuth and altitude, illuminated
fraction, geocentric Earth-Moon distance, sub-Earth selenographic coordinates
and solar colongitude directly, without using pylunar. The test checks
azimuth, zenith (90 - altitude), signed phase angle, distance, libration
latitude/longitude, solar longitude and solar latitude using the tolerances defined below.
"""

import math
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

import spicedmoon as spm

ephem = pytest.importorskip("ephem")

KERNELS_PATH = Path(os.environ.get("SPICEDMOON_KERNELS", "kernels"))

TOL_AZ_DEG = 0.04
TOL_ZE_DEG = 0.02
TOL_MPA_DEG = 0.95
TOL_DOM_KM = 1.3
TOL_LAT_DEG = 0.9
TOL_LON_DEG = 0.85
TOL_SUNLON_DEG = 0.25
TOL_SUNLAT_DEG = 0.04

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


@dataclass
class EphemData:
    azimuth: float
    zenith: float
    mpa: float
    earth_distance: float
    latitude: float
    longitude: float
    solar_longitude: float
    solar_latitude: float


def _ephem_values(utc_time, lat, lon, alt) -> "EphemData":
    observer = ephem.Observer()
    observer.lat = str(lat)
    observer.lon = str(lon)
    observer.elevation = alt
    observer.pressure = 0  # TODO is this ok?
    observer.date = ephem.Date(utc_time)
    moon = ephem.Moon(observer)

    illuminated_fraction = moon.moon_phase
    mpa = math.degrees(math.acos(max(-1.0, min(1.0, 2.0 * illuminated_fraction - 1.0))))
    if moon.elong > 0:
        mpa = -mpa

    sunlon = 90.0 - math.degrees(moon.colong)
    sunlon = (sunlon + 180.0) % 360.0 - 180.0
    if sunlon == -180.0:
        sunlon = 180.0

    return EphemData(
        math.degrees(moon.az),
        90.0 - math.degrees(moon.alt),
        mpa,
        moon.earth_distance * ephem.meters_per_au / 1000.0,
        math.degrees(moon.libration_lat),
        math.degrees(moon.libration_long),
        sunlon,
        math.degrees(moon.subsolar_lat),
    )


def _angle_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def test_get_moon_datas_matches_ephem(tmp_path):
    for station, (lat, lon, alt) in STATIONS.items():
        mds = spm.get_moon_datas(
            lat,
            lon,
            alt,
            TIMES,
            str(KERNELS_PATH),
            custom_kernel_path=str(tmp_path),
        )
        for utc_time, md in zip(TIMES, mds):
            edata = _ephem_values(utc_time, lat, lon, alt)
            assert _angle_diff(md.azimuth, edata.azimuth) < TOL_AZ_DEG, (
                f"{station} {utc_time}: azimuth {md.azimuth} != {edata.azimuth}"
            )
            assert abs(md.zenith - edata.zenith) < TOL_ZE_DEG, (
                f"{station} {utc_time}: zenith {md.zenith} != {edata.zenith}"
            )
            assert abs(md.mpa_deg - edata.mpa) < TOL_MPA_DEG, (
                f"{station} {utc_time}: phase angle {md.mpa_deg} != {edata.mpa}"
            )
            assert abs(md.dist_obs_moon - edata.earth_distance) < TOL_DOM_KM, (
                f"{station} {utc_time}: earth-moon distance {md.dist_obs_moon} != {edata.earth_distance}"
            )
            assert abs(md.lat_obs - edata.latitude) < TOL_LAT_DEG, (
                f"{station} {utc_time}: latitude {md.lat_obs} != {edata.latitude}"
            )
            assert abs(md.lon_obs - edata.longitude) < TOL_LON_DEG, (
                f"{station} {utc_time}: longitude {md.lon_obs} != {edata.longitude}"
            )
            lon_sun_deg = md.lon_sun_rad * 180 / math.pi
            assert abs(lon_sun_deg - edata.solar_longitude) < TOL_SUNLON_DEG, (
                f"{station} {utc_time}: solar longitude {lon_sun_deg} != {edata.solar_longitude}"
            )
            lat_sun_deg = md.lat_sun_rad * 180 / math.pi
            assert abs(lat_sun_deg - edata.solar_latitude) < TOL_SUNLAT_DEG, (
                f"{station} {utc_time}: solar latitude {lat_sun_deg} != {edata.solar_latitude}"
            )


def test_get_moon_datas_direct_geom_matches_ephem():
    for station, (lat, lon, alt) in STATIONS.items():
        mds = spm.get_moon_datas_llhs(
            [[lat, lon, alt / 1000] for _ in TIMES],
            TIMES,
            str(KERNELS_PATH),
        )
        for utc_time, md in zip(TIMES, mds):
            edata = _ephem_values(utc_time, lat, lon, alt)
            assert _angle_diff(md.azimuth, edata.azimuth) < TOL_AZ_DEG, (
                f"{station} {utc_time}: azimuth {md.azimuth} != {edata.azimuth}"
            )
            assert abs(md.zenith - edata.zenith) < TOL_ZE_DEG, (
                f"{station} {utc_time}: zenith {md.zenith} != {edata.zenith}"
            )
            assert abs(md.mpa_deg - edata.mpa) < TOL_MPA_DEG, (
                f"{station} {utc_time}: phase angle {md.mpa_deg} != {edata.mpa}"
            )
            assert abs(md.dist_obs_moon - edata.earth_distance) < TOL_DOM_KM, (
                f"{station} {utc_time}: earth-moon distance {md.dist_obs_moon} != {edata.earth_distance}"
            )
            assert abs(md.lat_obs - edata.latitude) < TOL_LAT_DEG, (
                f"{station} {utc_time}: latitude {md.lat_obs} != {edata.latitude}"
            )
            assert abs(md.lon_obs - edata.longitude) < TOL_LON_DEG, (
                f"{station} {utc_time}: longitude {md.lon_obs} != {edata.longitude}"
            )
            lon_sun_deg = md.lon_sun_rad * 180 / math.pi
            assert abs(lon_sun_deg - edata.solar_longitude) < TOL_SUNLON_DEG, (
                f"{station} {utc_time}: solar longitude {lon_sun_deg} != {edata.solar_longitude}"
            )
            lat_sun_deg = md.lat_sun_rad * 180 / math.pi
            assert abs(lat_sun_deg - edata.solar_latitude) < TOL_SUNLAT_DEG, (
                f"{station} {utc_time}: solar latitude {lat_sun_deg} != {edata.solar_latitude}"
            )
