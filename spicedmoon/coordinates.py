"""
Switch between planetographic and rectangular coordinates.
"""

import os
from datetime import datetime
from typing import List, Tuple, Union

import numpy as np
import spiceypy as spice

from .basics import dt_to_str, furnsh_safer, get_radii, is_lunar_frame
from .constants import BASIC_KERNELS, MOON_KERNELS


def _load_kernels(kernels_path: str) -> None:
    for kernel in BASIC_KERNELS + MOON_KERNELS:
        furnsh_safer(os.path.join(kernels_path, kernel))


def _validate_same_lengths(positions, times) -> None:
    if len(positions) != len(times):
        raise ValueError("`positions` and `times` must have the same length")


def _to_rectangular_same_frame(
    latlonheights: List[Tuple[float, float, float]],
    body: str,
    ignore_bodvrd: bool = True,
) -> List[List[float]]:
    """Convert planetographic coordinates to rectangular, using the same reference frame.

    Parameters
    ----------
    latlonheights : list of tuples of float
        Each tuple has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    body : str
        Name of the standard body the coordinates system references.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Returns
    -------
    pos : list of list of float
        Each inner list has 3 values: The rectangular coordinates in kilometers.
    """
    eq_rad, pol_rad = get_radii(body, ignore_bodvrd)
    flattening = (eq_rad - pol_rad) / eq_rad
    poss_iaus = []
    for llh in latlonheights:
        pos_iau = spice.pgrrec(
            body,
            spice.rpd() * llh[1],
            spice.rpd() * llh[0],
            llh[2],
            eq_rad,
            flattening,
        )
        poss_iaus.append(pos_iau)
    return poss_iaus


def _to_planetographic_same_frame(
    xyz_list: List[Tuple[float, float, float]],
    body: str,
    ignore_bodvrd: bool = True,
) -> List[List[float]]:
    """Convert rectangular coordinates to planetographic, using the same reference frame.

    Parameters
    ----------
    xyz_list : list of tuples of float
        Each tuple has 3 float values, corresponding to the x, y and z coordinates in kilometers.
    body : str
        Name of the standard body the coordinates system references.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Returns
    -------
    llh : list of list of float
        Each inner list has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    """
    eq_rad, pol_rad = get_radii(body, ignore_bodvrd)
    flattening = (eq_rad - pol_rad) / eq_rad
    llh_list = []
    for xyz in xyz_list:
        pos_iau = np.array(list(xyz))
        llh = spice.recpgr(body, pos_iau, eq_rad, flattening)
        llh_list.append(llh)
    for i, llh in enumerate(llh_list):
        lat = llh[1] * spice.dpr()
        lon = llh[0] * spice.dpr()
        alt = llh[2]
        while lon < -180:
            lon += 360
        while lon > 180:
            lon -= 360
        llh_list[i] = (lat, lon, alt)
    return llh_list


def _change_frames(coords: np.ndarray, source_frame: str, target_frame: str, et: float) -> np.ndarray:
    moon_in_source = is_lunar_frame(source_frame)
    moon_in_target = is_lunar_frame(target_frame)
    # Pure rotation
    if moon_in_source == moon_in_target:
        trans_matrix = spice.pxform(source_frame, target_frame, et)
        return spice.mxv(trans_matrix, coords)
    if moon_in_target:
        # Earth -> Moon: to lunar center and rotate
        moon_pos, _ = spice.spkpos("MOON", et, source_frame, "NONE", "EARTH")
        rotation = spice.pxform(source_frame, target_frame, et)
        translated = np.asarray(coords, dtype=float) - np.asarray(moon_pos, dtype=float)
        return spice.mxv(rotation, translated)
    # Moon -> Earth: rotate and to lunar center
    moon_pos, _ = spice.spkpos("MOON", et, target_frame, "NONE", "EARTH")
    rotation = spice.pxform(source_frame, target_frame, et)
    rotated = spice.mxv(rotation, coords)
    return rotated + np.asarray(moon_pos, dtype=float)


def _to_rectangular_multiple(
    latlonheights: List[Tuple[float, float, float]],
    body: str,
    ets: List[float],
    source_frame: str = "IAU_EARTH",
    target_frame: str = "J2000",
    ignore_bodvrd: bool = True,
):
    """Convert planetographic coordinates to rectangular, also changing the reference frame.

    Parameters
    ----------
    latlonheights : list of tuples of float
        Each tuple has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    body : str
        Name of the standard body the coordinates system references.
    ets : list of float
        Timestamps at which the positions coordinates are being changed. Must have the
        same length as the positions list.
    source_frame : str
        Original reference frame `xyz_list` is on.
    target_frame : str
        Target reference frame output will be on.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Raises
    ------
    ValueError
        If the positions list and `ets` have different lengths.

    Returns
    -------
    pos : list of list of float
        Each inner list has 3 values: The rectangular coordinates in kilometers.
    """
    _validate_same_lengths(latlonheights, ets)
    if not latlonheights:
        return []
    eq_rad, pol_rad = get_radii(body, ignore_bodvrd)
    flattening = (eq_rad - pol_rad) / eq_rad
    poss_iaus = []
    for llh, et in zip(latlonheights, ets):
        pos_iau = spice.pgrrec(
            body,
            spice.rpd() * llh[1],
            spice.rpd() * llh[0],
            llh[2],
            eq_rad,
            flattening,
        )
        poss_iaus.append(_change_frames(pos_iau, source_frame, target_frame, et))
    return poss_iaus


def _to_planetographic_multiple(
    xyz_list: List[Tuple[float, float, float]],
    body: str,
    ets: List[float],
    source_frame: str = "J2000",
    target_frame: str = "IAU_EARTH",
    ignore_bodvrd: bool = True,
) -> List[List[float]]:
    """Convert rectangular coordinates to planetographic, also changing the reference frame.

    Parameters
    ----------
    xyz_list : list of tuples of float
        Each tuple has 3 float values, corresponding to the x, y and z coordinates in kilometers.
    body : str
        Name of the standard body the coordinates system references.
    ets : list of float
        Timestamps at which the positions coordinates are being changed. Must have the
        same length as the positions list.
    source_frame : str
        Original reference frame `xyz_list` is on.
    target_frame : str
        Target reference frame output will be on.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Raises
    ------
    ValueError
        If the positions list and `ets` have different lengths.

    Returns
    -------
    llh : list of list of float
        Each inner list has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    """
    _validate_same_lengths(xyz_list, ets)
    if not xyz_list:
        return []
    eq_rad, pol_rad = get_radii(body, ignore_bodvrd)
    flattening = (eq_rad - pol_rad) / eq_rad
    llh_list = []
    for xyz, et in zip(xyz_list, ets):
        pos_iau = np.array(list(xyz))
        pos_iau_proc = _change_frames(pos_iau, source_frame, target_frame, et)
        llh = spice.recpgr(body, pos_iau_proc, eq_rad, flattening)
        llh_list.append(llh)
    for i, llh in enumerate(llh_list):
        lat = llh[1] * spice.dpr()
        lon = llh[0] * spice.dpr()
        alt = llh[2]
        while lon < -180:
            lon += 360
        while lon > 180:
            lon -= 360
        llh_list[i] = (lat, lon, alt)
    return llh_list


def limit_planetographic(lat, lon, limit_lat=90, limit_lon=180):
    if lat > limit_lat:
        lat = limit_lat + (limit_lat - lat)
        lon -= limit_lon
    elif lat < -limit_lat:
        lat = -limit_lat - (limit_lat + lat)
        lon += limit_lon
    while lon > limit_lon:
        lon -= limit_lon * 2
    while lon < -limit_lon:
        lon += limit_lon * 2
    return lat, lon


def to_rectangular_same_frame(
    latlonheights: List[Tuple[float, float, float]],
    body: str,
    kernels_path: str,
    ignore_bodvrd: bool = True,
) -> List[List[float]]:
    """Convert planetographic coordinates to rectangular without changing frames.

    Loads the required kernels from `kernels_path` before calling
    `_to_rectangular_same_frame`, and unloads them afterwards.

    Parameters
    ----------
    latlonheights : list of tuples of float
        Each tuple has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    body : str
        Name of the standard body the coordinates system references.
    kernels_path : str
        Path where the SPICE kernels are stored.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Returns
    -------
    pos : list of list of float
        Each inner list has 3 values: The rectangular coordinates in kilometers.
    """
    _load_kernels(kernels_path)
    try:
        return _to_rectangular_same_frame(latlonheights, body, ignore_bodvrd)
    finally:
        spice.kclear()


def to_planetographic_same_frame(
    xyz_list: List[Tuple[float, float, float]],
    body: str,
    kernels_path: str,
    ignore_bodvrd: bool = True,
) -> List[List[float]]:
    """Convert rectangular coordinates to planetographic without changing frames.

    Loads the required kernels from `kernels_path` before calling
    `_to_planetographic_same_frame`, and unloads them afterwards.

    Parameters
    ----------
    xyz_list : list of tuples of float
        Each tuple has 3 float values, corresponding to the x, y and z coordinates in kilometers.
    body : str
        Name of the standard body the coordinates system references.
    kernels_path : str
        Path where the SPICE kernels are stored.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Returns
    -------
    llh : list of list of float
        Each inner list has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    """
    _load_kernels(kernels_path)
    try:
        return _to_planetographic_same_frame(xyz_list, body, ignore_bodvrd)
    finally:
        spice.kclear()


def to_rectangular_multiple(
    latlonheights: List[Tuple[float, float, float]],
    body: str,
    times: Union[List[str], List[datetime]],
    kernels_path: str,
    source_frame: str = "IAU_EARTH",
    target_frame: str = "J2000",
    ignore_bodvrd: bool = True,
):
    """Convert planetographic coordinates to rectangular, also changing the reference frame.

    Loads the required kernels from `kernels_path` before calling
    `_to_rectangular_multiple`, and unloads them afterwards.

    Parameters
    ----------
    latlonheights : list of tuples of float
        Each tuple has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    body : str
        Name of the standard body the coordinates system references.
    times : list of str | list of datetime
        Timestamps at which the positions coordinates are being changed. Must have the
        same length as the positions list.
        If they are str, they must be in a valid UTC format allowed by SPICE, such as
        %Y-%m-%d %H:%M:%S.
        If they are datetimes they must be timezone aware, or they will be understood
        as computer local time.
    kernels_path : str
        Path where the SPICE kernels are stored.
    source_frame : str
        Original reference frame `xyz_list` is on.
    target_frame : str
        Target reference frame output will be on.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Raises
    ------
    ValueError
        If the positions list and `times` have different lengths.

    Returns
    -------
    pos : list of list of float
        Each inner list has 3 values: The rectangular coordinates in kilometers.
    """
    _validate_same_lengths(latlonheights, times)
    if not latlonheights:
        return []
    _load_kernels(kernels_path)
    try:
        utc_times = dt_to_str(times)
        ets = spice.str2et(utc_times)
        return _to_rectangular_multiple(latlonheights, body, ets, source_frame, target_frame, ignore_bodvrd)
    finally:
        spice.kclear()


def to_planetographic_multiple(
    xyz_list: List[Tuple[float, float, float]],
    body: str,
    times: Union[List[str], List[datetime]],
    kernels_path: str,
    source_frame: str = "J2000",
    target_frame: str = "IAU_EARTH",
    ignore_bodvrd: bool = True,
) -> List[List[float]]:
    """Convert rectangular coordinates to planetographic, also changing the reference frame.

    Loads the required kernels from `kernels_path` before calling
    `_to_planetographic_multiple`, and unloads them afterwards.

    Parameters
    ----------
    xyz_list : list of tuples of float
        Each tuple has 3 float values, corresponding to the x, y and z coordinates in kilometers.
    body : str
        Name of the standard body the coordinates system references.
    times : list of str | list of datetime
        Timestamps at which the positions coordinates are being changed. Must have the
        same length as the positions list.
        If they are str, they must be in a valid UTC format allowed by SPICE, such as
        %Y-%m-%d %H:%M:%S.
        If they are datetimes they must be timezone aware, or they will be understood
        as computer local time.
    kernels_path : str
        Path where the SPICE kernels are stored.
    source_frame : str
        Original reference frame `xyz_list` is on.
    target_frame : str
        Target reference frame output will be on.
    ignore_bodvrd : bool
        If True, use the package radii constants instead of SPICE's `bodvrd`.

    Raises
    ------
    ValueError
        If the positions list and `times` have different lengths.

    Returns
    -------
    llh : list of list of float
        Each inner list has 3 float values:
        - lat: Latitude in decimal degrees
        - lon: Longitude in decimal degrees
        - hhh: Height (distance to surface) in kilometers
    """
    _validate_same_lengths(xyz_list, times)
    if not xyz_list:
        return []
    _load_kernels(kernels_path)
    try:
        utc_times = dt_to_str(times)
        ets = spice.str2et(utc_times)
        return _to_planetographic_multiple(xyz_list, body, ets, source_frame, target_frame, ignore_bodvrd)
    finally:
        spice.kclear()
