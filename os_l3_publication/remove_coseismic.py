from datetime import datetime, timedelta
from typing import Union, Tuple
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
    eqfile : str, optional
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
    lat1 = eqdef.epi_lat - eqdef.del_lat
    lat2 = eqdef.epi_lat + eqdef.del_lat
    lon1 = eqdef.epi_lon - eqdef.del_lon
    lon2 = eqdef.epi_lon + eqdef.del_lon
    mask_box = box_mask(lat=lat, lon=lon, lat1=lat1, lat2=lat2, lon1=lon1, lon2=lon2)

    # --- Daily vs monthly detection (same logic as original)
    pre_y, pre_m = eqdef.pre_year, eqdef.pre_month
    aft_y, aft_m = eqdef.aft_year, eqdef.aft_month
    py, pm, pd = last_of_month(y=pre_y, m=pre_m)
    ay, am, ad = first_of_next_month(y=aft_y, m=aft_m)
    pre_last = datetime(year=py, month=pm, day=pd)
    aft_first = datetime(year=ay, month=am, day=ad)
    sampling = "daily" if ((time >= pre_last) & (time <= aft_first)).sum() > 1 else "monthly"

    # Event-adjacent bounds
    eve = datetime(year=eqdef.eve_year, month=eqdef.eve_month, day=eqdef.eve_day)
    if sampling == "daily":
        pre_dt = eve - np.timedelta64(1, "D")
        aft_dt = eve + np.timedelta64(1, "D")
    else:
        # monthly: previous month's last day, next month's first day
        pm_y, pm_m = (eqdef.eve_year, eqdef.eve_month - 1) if eqdef.eve_month > 1 else (eqdef.eve_year - 1, 12)
        y2, m2, d2 = last_of_month(y=pm_y, m=pm_m)
        pre_dt = datetime(year=y2, month=m2, day=d2)
        y3, m3, d3 = first_of_next_month(eqdef.eve_year, eqdef.eve_month)
        aft_dt = datetime(year=y3, month=m3, day=d3)

    # --- Pre/Post spatial means (anomalies) in wide windows like the script
    pre_sel = (time >= datetime(year=2000, month=1, day=1)) & (time <= pre_dt)
    pst_sel = (time >= aft_dt) & (time <= datetime(year=2100, month=12, day=31))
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
    sel = (time >= np.datetime64("2000-01-01")) & (time <= pre_dt)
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
    sel = (time >= aft_dt) & (time <= datetime(year=2100, month=12, day=31))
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


def box_mask(lat: np.ndarray, lon: np.ndarray, lat1: float, lat2: float,
              lon1: float, lon2: float) -> np.ndarray:
    """2D mask (lat, lon) = 1 inside the geographic box, else 0 (with lon wrap)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lo, hi = sorted([lat1, lat2])
    mlat = (lat >= lo) & (lat <= hi)
    mlon = in_lon_box(lon_vals=lon, lon1=lon1, lon2=lon2)

    return mlat[:, None].astype(float) * mlon[None, :].astype(float)


def in_lon_box(lon_vals: np.ndarray, lon1: float, lon2: float) -> np.ndarray:
    """
    Boolean mask for longitudes inside [lon1, lon2] on a [0,360) axis.
    Wrap-around supported if lon1 > lon2.
    """
    x = (lon_vals % 360.0 + 360.0) % 360.0
    a = (lon1 % 360 + 360) % 360
    b = (lon2 % 360 + 360) % 360
    if a <= b:
        return (x >= a) & (x <= b)
    else:
        return (x >= a) | (x <= b)

def smooth(field_2d: np.ndarray, passes: int = 2) -> np.ndarray:
    """Apply 3×3 mean filter multiple passes."""
    g = np.asarray(field_2d, dtype=float)
    for _ in range(max(1, passes)):
        g = avg3x3(g, periodic_lon=True)
    return g


def avg3x3(field_2d: np.ndarray, periodic_lon: bool = True) -> np.ndarray:
    """Simple 3×3 mean filter (approximates CDO smooth9)."""
    f = np.asarray(field_2d, dtype=float)
    ny, nx = f.shape
    out = np.zeros_like(f)
    shifts = [(-1,-1), (-1,0), (-1,1),
              ( 0,-1), ( 0,0), ( 0,1),
              ( 1,-1), ( 1,0), ( 1,1)]
    for dy, dx in shifts:
        yy = np.clip(np.arange(ny) + dy, 0, ny-1)
        xx = (np.arange(nx) + dx) % nx if periodic_lon else np.clip(np.arange(nx) + dx, 0, nx-1)
        out += f[yy[:, None], xx[None, :]]
    return out / 9.0

def last_of_month(y: int, m: int) -> Tuple[int, int, int]:
    """Return (y, m, last_day)."""
    if m not in range(1, 13):
        raise ValueError(f"Invalid month: {m}")
    if m == 12:
        return y, m, 31
    first_next = datetime(year=y + (m // 12), month=(m % 12) + 1, day=1)
    last = first_next - timedelta(days=1)
    return last.year, last.month, last.day

def first_of_next_month(y: int, m: int) -> Tuple[int, int, int]:
    """Return (y, m, 1) of the next month."""
    if m not in range(1, 13):
        raise ValueError(f"Invalid month: {m}")
    if m == 12:
        return y + 1, 1, 1
    return y, m + 1, 1


