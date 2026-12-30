"""
Solar related geometries.
"""

import os
from datetime import datetime
from typing import List, Union

import numpy as np
import spiceypy as spice

from .basics import furnsh_safer, get_radii_moon, times_to_ets
from .constants import BASIC_KERNELS, MOON_KERNELS
from .coordinates import limit_planetographic
from .types import MoonSunData


def _get_sun_moon_data_et(
    et_date: float,
    ignore_bodvrd: bool = True,
) -> MoonSunData:
    m_eq_rad, m_pol_rad = get_radii_moon(ignore_bodvrd)
    flattening = (m_eq_rad - m_pol_rad) / m_eq_rad
    # Calculate selenographic longitude of sun
    sun_spoint, _, _ = spice.subslr("INTERCEPT/ELLIPSOID", "MOON", et_date, "MOON_ME", "NONE", "SUN")
    lon_sun_rad, lat_sun_rad, _ = spice.recpgr("MOON", sun_spoint, m_eq_rad, flattening)

    # Calculate the distance between sun and moon (AU)
    state, _ = spice.spkezr("MOON", et_date, "MOON_ME", "NONE", "SUN")
    dist_sun_moon_km = np.sqrt(state[0] ** 2 + state[1] ** 2 + state[2] ** 2)
    dist_sun_moon_au = spice.convrt(dist_sun_moon_km, "KM", "AU")

    lat_sun_rad, lon_sun_rad = limit_planetographic(lat_sun_rad, lon_sun_rad, np.pi / 2, np.pi)

    return MoonSunData(lon_sun_rad, lat_sun_rad, dist_sun_moon_km, dist_sun_moon_au)


def get_sun_moon_data(
    utc_time: str,
    ignore_bodvrd: bool = True,
) -> MoonSunData:
    """
    Obtain solar selenographic coordinates for a specific timestamp.

    Parameters
    ----------
    utc_time : str
        Timestamp of the wanted selenographic coordinates.
        It must be in UTC and in a SPICE-compatible format, such as %Y-%m-%d %H:%M:%S.
    ignore_bodvrd : bool
        Ignore the SPICE function bodvrd for the calculation of the Moon's radii and use
        `spicedmoon` default lunar radii values, which are more accurate. True by default.

    Returns
    -------
    msd: MoonSunData
        Solar selenographic coordinates at the given timestamp.
    """
    et_date = spice.str2et(utc_time)
    return _get_sun_moon_data_et(et_date, ignore_bodvrd)


def get_sun_moon_datas(
    times: Union[List[str], List[datetime]],
    kernels_path: str,
    ignore_bodvrd: bool = True,
) -> List[MoonSunData]:
    """
    Obtain solar selenographic coordinates for multiple timestamps.

    Parameters
    ----------
    times : list of str | list of datetime
        Timestamps of the wanted selenographic coordinates.
        If `str`, they must be in UTC in a SPICE-compatible format, such as %Y-%m-%d %H:%M:%S.
        If they are datetimes, timezone-aware values are converted to UTC, and
        timezone-naive values are assumed to be UTC.
    kernels_path : str
        Path where the SPICE kernels are stored.
    ignore_bodvrd : bool
        Ignore the SPICE function bodvrd for the calculation of the Moon's radii and use
        `spicedmoon` default lunar radii values, which are more accurate. True by default.

    Returns
    -------
    msds : list of MoonSunData
        Solar selenographic coordinates at the given timestamps.
    """
    if len(times) == 0:
        return []
    kernels = BASIC_KERNELS + MOON_KERNELS
    for kernel in kernels:
        k_path = os.path.join(kernels_path, kernel)
        furnsh_safer(k_path)

    ets = times_to_ets(times)
    msds = []
    for et in ets:
        msd = _get_sun_moon_data_et(et, ignore_bodvrd)
        msds.append(msd)
    spice.kclear()
    return msds
