"""
Common basic functions that help and improve in SPICE usage.
"""

import time
import warnings
from datetime import datetime, timezone
from typing import List, Tuple, Union

import spiceypy as spice

from .constants import EARTH_EQ_RAD, EARTH_POL_RAD, MOON_EQ_RAD, MOON_POL_RAD


def furnsh_safer(k_path: str):
    """
    Performs SPICE's `furnsh_c`, but in case that it fails it tries again after a small time
    interval. Furnsh very rarely crashes, but it can be solved trying again.

    Parameters
    ----------
    k_path : str
        Path of the kernel to load.
    """
    try:
        spice.furnsh(k_path)
    except Exception:
        time.sleep(2)
        spice.furnsh(k_path)


def is_lunar_frame(frame: str) -> bool:
    """Return whether a reference frame name belongs to a lunar frame."""
    return "MOON" in frame


def _is_dt_tz_aware(dt: datetime) -> bool:
    """Checks if a datetime is timezone aware or not

    Parameters
    ----------
    dt: datetime
        Datetime to check timezone-awareness

    Returns
    -------
    is_aware: bool
        Timezone-awareness of the datetime
    """
    return dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) is not None


def dt_to_str(dts: Union[List[datetime], List[str]]) -> List[str]:
    """Convert a list of datetimes into a list of string dates in a valid SPICE `str` format.

    Parameters
    ----------
    dts: list of datetimes | list of str
        List of datetimes that will be converted to `str`. Timezone-aware datetimes
        are converted to UTC; timezone-naive datetimes are assumed to be UTC.
        Sub-second precision (microseconds) is preserved when present.
        A list of already `str` can be given instead, and it will be returned without
        change.

    Returns
    -------
    utc_times: list of str
        List of the timestamps in a valid `str` format for SPICE.
    """
    utc_times = []
    for dt in dts:
        if isinstance(dt, datetime):
            dt_utc = _dt_to_utc_naive(dt)
            utc_time = dt_utc.strftime("%Y-%m-%d %H:%M:%S")
            if dt_utc.microsecond:
                utc_time += f".{dt_utc.microsecond:06d}"
            utc_times.append(utc_time)
        else:
            utc_times.append(dt)
    return utc_times


def _dt_to_utc_naive(dt: datetime) -> datetime:
    """Convert a datetime to UTC, assuming UTC for timezone-naive values."""
    if _is_dt_tz_aware(dt):
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    warnings.warn(
        "Using timezone-naive datetime object; assuming UTC",
        RuntimeWarning,
        stacklevel=3,
    )
    return dt


def times_to_ets(times: Union[List[str], List[datetime]]) -> List[float]:
    """Convert a list of `str` or `datetime` timestamps to SPICE ephemeris times.

    Parameters
    ----------
    times : list of str | list of datetime
        Timestamps to convert.
        If they are str, they must be in a valid UTC format allowed by SPICE, such as
        %Y-%m-%d %H:%M:%S.
        If they are datetime, timezone-aware values are converted to UTC and
        timezone-naive values are assumed to be UTC. Microseconds are preserved.

    Returns
    -------
    ets : list of float
        SPICE ephemeris times (TDB seconds past J2000).
    """
    ets = []
    for t in times:
        if isinstance(t, datetime):
            ets.append(spice.datetime2et(_dt_to_utc_naive(t)))
        else:
            ets.append(spice.str2et(t))
    return ets


def get_radii_moon(ignore_bodvrd: bool = True) -> Tuple[float, float]:
    """
    Obtain moon radii.

    Parameters
    ----------
    ignore_bodvrd: bool
        If True, assign default values instead of obtaining them through spice's bodvrd
        which yields less accurate lunar radii. True by default.

    Returns
    -------
    eq_rad: float
        Equatorial radius of the Moon.
    pol_rad: float
        Polar radius of the Moon.
    """
    eq_rad, pol_rad = MOON_EQ_RAD, MOON_POL_RAD
    if not ignore_bodvrd:
        # The ones obtained with bodvrd are not accurate, from a generic espherical model
        _, radii_moon = spice.bodvrd("MOON", "RADII", 3)
        eq_rad, pol_rad = radii_moon[0], radii_moon[2]
    return eq_rad, pol_rad


def get_radii_earth(ignore_bodvrd: bool = True) -> Tuple[float, float]:
    """
    Obtain earth radii.

    Parameters
    ----------
    ignore_bodvrd: bool
        If True, assign default values instead of obtaining them through spice's bodvrd
        which yields the same values. Ignoring avoids needing to have SPICE kernels loaded.
        True by default.

    Returns
    -------
    eq_rad: float
        Equatorial radius of the Earth.
    pol_rad: float
        Polar radius of the Earth.
    """
    eq_rad, pol_rad = EARTH_EQ_RAD, EARTH_POL_RAD
    if not ignore_bodvrd:
        _, radii_earth = spice.bodvrd("EARTH", "RADII", 3)
        eq_rad, pol_rad = radii_earth[0], radii_earth[2]
    return eq_rad, pol_rad


def get_radii(body: str, ignore_bodvrd: bool = True) -> Tuple[float, float]:
    """
    Obtain a specific body radii.

    Parameters
    ----------
    body: str
        Body name from which to obtain the radii. If `ignore_bodvrd` is True, it
        can only be either MOON or EARTH.
    ignore_bodvrd: bool
        If True, assign default values instead of obtaining them through spice's bodvrd
        which yields the same or less accurate values, depending on the body.
        True by default.

    Returns
    -------
    eq_rad: float
        Equatorial radius of the body.
    pol_rad: float
        Polar radius of the body.
    """
    if body.upper() == "EARTH":
        return get_radii_earth(ignore_bodvrd)
    elif body.upper() == "MOON":
        return get_radii_moon(ignore_bodvrd)
    elif not ignore_bodvrd:
        _, radii = spice.bodvrd(body, "RADII", 3)
        return radii[0], radii[2]
    raise NotImplementedError('With `ignore_bodvrd`=True `body` must be either "MOON" or "EARTH"')
