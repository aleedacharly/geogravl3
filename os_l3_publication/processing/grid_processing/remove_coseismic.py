#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Remove coseismic functions for os_l3_publication package."""
from datetime import datetime, timedelta
from typing import Tuple
import numpy as np

from os_l3_publication.datamodels.grids import Grid3DObject
from os_l3_publication.io.readers import parse_eqfile


def remove_coseismic_signal(
    grid: "Grid3DObject",
    eqfile
) -> Grid3DObject:
    """
    Empirically estimate and remove the co-seismic signal from a TWS time series.

    Inputs
    ------
    grid : Grid3DObject
        Input grid; 'grid.grid' is interpreted as TWS with shape (time, lat, lon).
        'grid.dates' are the timestamps (datetime.date / datetime / np.datetime64 / str).
        'grid.lat' (lat), 'grid.lon' (lon) are 1D coordinates.
    eqfile : str
        Path to earthquake ASCII file (same structure as the original script).

    Output
    ------
    Grid3DObject
        A copy of the input with 'grid' replaced by the adjusted TWS.
    """
    # --- Resolve earthquake definition
    eqdef = parse_eqfile(eqfile=eqfile)

    # --- Extract arrays
    tws = grid.grid
    lat = grid.lat
    lon = grid.lon
    time = grid.dates

    # --- Time-mean removal (anomaly)
    tws_mean = np.nanmean(tws, axis=0, keepdims=True)   # (1, lat, lon)
    gsma = tws - tws_mean                                # (time, lat, lon)

    # --- Event box (+ padding)
    addzone = 3.0
    lat1 = eqdef.epi_lat - eqdef.del_lat - addzone
    lat2 = eqdef.epi_lat + eqdef.del_lat + addzone
    lon1 = eqdef.epi_lon - eqdef.del_lon - addzone
    lon2 = eqdef.epi_lon + eqdef.del_lon + addzone
    mask_box = box_mask(lat=lat, lon=lon, lat1=lat1, lat2=lat2, lon1=lon1, lon2=lon2)

    # --- Daily vs monthly detection (same logic as original)
    pre_y, pre_m = eqdef.pre_year, eqdef.pre_month
    aft_y, aft_m = eqdef.aft_year, eqdef.aft_month
    py, pm, pd = last_of_month(y=pre_y, m=pre_m)
    pre_last = datetime(year=py, month=pm, day=pd).date()
    aft_first = datetime(year=aft_y, month=aft_m, day=1).date()
    sampling = "daily" if ((time >= pre_last) & (time <= aft_first)).sum() > 1 else "monthly"

    # Event-adjacent bounds
    eve = datetime(year=eqdef.eve_year, month=eqdef.eve_month, day=eqdef.eve_day).date()
    if sampling == "daily":
        pre_dt = eve - np.timedelta64(1, "D")
        aft_dt = eve + np.timedelta64(1, "D")
    else:
        # monthly: previous month's last day, next month's first day
        pm_y, pm_m = (eqdef.eve_year, eqdef.eve_month - 1) if eqdef.eve_month > 1 else (eqdef.eve_year - 1, 12)
        y2, m2, d2 = last_of_month(y=pm_y, m=pm_m)
        pre_dt = datetime(year=y2, month=m2, day=d2).date()
        y3, m3, d3 = first_of_next_month(eqdef.eve_year, eqdef.eve_month)
        aft_dt = datetime(year=y3, month=m3, day=d3).date()

    # --- Pre/Post spatial means (anomalies) in wide windows like the script
    pre_sel = (time >= datetime(year=2000, month=1, day=1).date()) & (time <= pre_dt)
    pst_sel = (time >= aft_dt) & (time <= datetime(year=2100, month=12, day=31).date())
    if not pre_sel.any():
        raise ValueError("No time steps found before the event window.")
    if not pst_sel.any():
        raise ValueError("No time steps found after the event window.")

    preco = np.nanmean(gsma[pre_sel, :, :], axis=0)    # (lat, lon)
    pstco = np.nanmean(gsma[pst_sel, :, :], axis=0)    # (lat, lon)

    # --- Apply geographic box (outside -> 0) and smooth edges
    prebox = preco * mask_box
    pstbox = pstco * mask_box
    presig = smooth(field_2d=prebox, passes=2)
    pstsig = smooth(field_2d=pstbox, passes=2)

    # --- Build adjusted series
    out = tws.copy()

    # a) subtract presig before event
    sel = (time >= datetime(year=2000, month=1, day=1).date()) & (time <= pre_dt)
    if sel.any():
        out[sel, :, :] -= presig[None, :, :]

    # b) subtract partial signal at the event epoch(s)
    if sampling == "daily":
        parsig = 0.5 * (presig + pstsig)
        sel = (time == eve)
    else:
        facpre = eqdef.eve_day               # fixed 31-day logic as in the script
        facpst = 31 - eqdef.eve_day
        parsig = (facpre * presig + facpst * pstsig) / 31.0
        sel = (time >= pre_dt) & (time <= aft_dt)

    if sel.any():
        out[sel, :, :] -= parsig[None, :, :]

    # c) subtract pstsig after event
    sel = (time >= aft_dt) & (time <= datetime(year=2100, month=12, day=31).date())
    if sel.any():
        out[sel, :, :] -= pstsig[None, :, :]

    # --- Return a new Grid3DObject with the adjusted grid
    adjusted = Grid3DObject(
        grid=out,
        dates=np.array(grid.dates, copy=True),
        lon=np.array(grid.lon, copy=True),
        lat=np.array(grid.lat, copy=True),
    )

    return adjusted


def box_mask(lat: np.ndarray, lon: np.ndarray, lat1: float, lat2: float, lon1: float, lon2: float) -> np.ndarray:
    """
    Create a geographical mask for a defined latitude and longitude box.

    This function generates a mask array where the specific region defined by latitude
    and longitude boundaries is marked, combining latitude and longitude masks.
    The output mask can be useful for extracting or filtering data within a
    certain spatial boundary.

    Args:
        lat (np.ndarray): Latitude values as a NumPy array.
        lon (np.ndarray): Longitude values as a NumPy array.
        lat1 (float): Lower latitude bound in degrees.
        lat2 (float): Upper latitude bound in degrees.
        lon1 (float): Lower longitude bound in degrees.
        lon2 (float): Upper longitude bound in degrees.

    Returns:
        np.ndarray: A 2D NumPy array where elements represent the geographical mask
                    for the given latitude and longitude box.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lo, hi = sorted([lat1, lat2])
    mlat = (lat >= lo) & (lat <= hi)
    mlon = in_lon_box(lon_vals=lon, lon1=lon1, lon2=lon2)

    return mlat[:, None].astype(float) * mlon[None, :].astype(float)


def in_lon_box(lon_vals: np.ndarray, lon1: float, lon2: float) -> np.ndarray:
    """
    Determine whether longitudes are inside a specified range, wrapping of longitude values within the range [0, 360).

    Parameters:
        lon_vals (np.ndarray): Array of longitude values to be checked.
        lon1 (float): Start of the longitude range (inclusive).
        lon2 (float): End of the longitude range (inclusive).

    Returns:
        np.ndarray: A boolean array where True indicates that the corresponding longitude value
        is within the specified range. Handles wrapping around the 0 to 360 longitude boundary.
    """
    x = (lon_vals % 360.0 + 360.0) % 360.0
    a = (lon1 % 360 + 360) % 360
    b = (lon2 % 360 + 360) % 360
    if a <= b:
        return (x >= a) & (x <= b)
    else:
        return (x >= a) | (x <= b)


def smooth(field_2d: np.ndarray, passes: int = 2) -> np.ndarray:
    """
    Smooth a 2D field by applying a 3x3 averaging filter for a specific number of passes.

    The function uses periodic boundary conditions
    along the longitudinal direction and ensures the input is converted
    to a float array before smoothing.

    Parameters:
    field_2d: np.ndarray
        The 2D array to be smoothed.
    passes: int, default=2
        The number of smoothing passes to apply. If less than one, it is
        treated as one pass at a minimum.

    Returns:
    np.ndarray
        The smoothed 2D array after applying the specified number of passes.
    """
    g = np.asarray(field_2d, dtype=float)
    for _ in range(max(1, passes)):
        g = avg3x3(g, periodic_lon=False)
    return g


def avg3x3(field_2d: np.ndarray, periodic_lon: bool = True) -> np.ndarray:
    """
    Calculate the 3x3 average of numerical values within a 2D field.

    This function processes a 2D numerical field (such as geographic or raster data)
    to compute the average value of every 3x3 grid of numbers centered at each cell.
    It supports optional periodic boundary conditions along the longitudinal axis,
    allowing seamless wrapping behavior.

    Parameters:
    field_2d: np.ndarray
        A 2-dimensional NumPy array representing the input field to process. Each element
        is treated as a single cell's numerical value in the grid.

    periodic_lon: bool
        Specifies whether the longitude (horizontal axis) wraps around, enabling
        periodic boundary conditions. Defaults to True.

    Returns:
    np.ndarray
        A 2-dimensional NumPy array of the same shape as the input, where each element
        value corresponds to the computed 3x3 average centered at that cell.
    """
    f = np.asarray(field_2d, dtype=float)
    ny, nx = f.shape
    out_sum = np.zeros_like(f)
    out_count = np.zeros_like(f)

    shifts = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1), (0, 0), (0, 1),
              (1, -1), (1, 0), (1, 1)]

    for dy, dx in shifts:
        yy = np.clip(np.arange(ny) + dy, 0, ny - 1)
        if periodic_lon:
            xx = (np.arange(nx) + dx) % nx
        else:
            xx = np.clip(np.arange(nx) + dx, 0, nx - 1)

        vals = f[yy[:, None], xx[None, :]]
        mask = ~np.isnan(vals)
        out_sum += np.where(mask, vals, 0.0)
        out_count += mask.astype(float)

    # Avoid division by zero
    with np.errstate(invalid="ignore", divide="ignore"):
        out = out_sum / out_count
    out[out_count == 0] = np.nan

    return out


def last_of_month(y: int, m: int) -> Tuple[int, int, int]:
    """
    Calculate the last day of a given month and year.

    This function determines the last day of the specified month in the given year.
    It handles the transition between months and years, correctly computing the
    final day of the current month.

    Parameters:
    y: int
        The year for which the last day of the month is to be calculated.
    m: int
        The month (1-12) for which the last day is to be calculated.

    Returns:
    Tuple[int, int, int]
        A tuple containing the year, month, and the last day of the provided
        month.

    Raises:
    ValueError
        If the provided month is not in the valid range of 1 to 12.
    """
    if m not in range(1, 13):
        raise ValueError(f"Invalid month: {m}")
    if m == 12:
        return y, m, 31
    first_next = datetime(year=y + (m // 12), month=(m % 12) + 1, day=1)
    last = first_next - timedelta(days=1)
    return last.year, last.month, last.day


def first_of_next_month(y: int, m: int) -> Tuple[int, int, int]:
    """
    Calculate the date of the first day of the next month based on the given year and month.

    The function determines the next month and adjusts the year if the current month
    is December. It raises an exception if the provided month is not within the valid
    range of 1 to 12.

    Parameters:
    y (int): The year.
    m (int): The month (1-12).

    Returns:
    Tuple[int, int, int]: A tuple containing the following:
        - The year of the first day of the next month.
        - The month of the first day of the next month.
        - The day of the first day of the next month (always 1).

    Raises:
    ValueError: If the input month (m) is not in the range 1 to 12.
    """
    if m not in range(1, 13):
        raise ValueError(f"Invalid month: {m}")
    if m == 12:
        return y + 1, 1, 1
    return y, m + 1, 1
