# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Utils module."""

import calendar
import datetime as dt
import logging
import os
import sys
from typing import Dict, Union, List
import re
import numpy as np
from scipy.spatial import cKDTree

from ..config import path_resources
from ..processing.global_constants import constants
from ..datamodels.grids import Grid2DObject, Grid3DObject


def get_constant(name: str):
    """
    Return the value of a global constant by name.

    Parameters:
        name (str): The name of the constant.

    Returns:
        The value of the constant if it exists, otherwise raises AttributeError.
    """
    if hasattr(constants, name):
        return getattr(constants, name)
    else:
        raise AttributeError(f"Constant '{name}' not found.")


def create_logger(config_dict: Dict) -> logging.Logger:
    """
    Create and configure a logger based on the provided configuration.

    Parameters:
        config_dict (dict): Dictionary containing pipeline configurations.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logging_dir = config_dict["default_settings"]["output_folder"]
    logging_level = logging.getLevelName(config_dict["optional_settings"]["logging_level"])

    log_formatter = logging.Formatter("[%(levelname)-5.5s]  %(message)s")
    logger = logging.getLogger(__name__)
    logger.handlers.clear()  # Avoid duplicate logs if this is called multiple times

    os.makedirs(logging_dir, exist_ok=True)
    file_handler = logging.FileHandler(f"{logging_dir}/os_l3_logfile.log", mode="w")
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)

    logger.setLevel(logging_level)

    return logger


def create_test_logger() -> logging.Logger:
    """
    Create and configure a logger.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logging_level = logging.getLevelName("DEBUG")

    log_formatter = logging.Formatter("[%(levelname)-5.5s]  %(message)s")
    logger = logging.getLogger(__name__)
    logger.handlers.clear()  # Avoid duplicate logs if this is called multiple times

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)

    logger.setLevel(logging_level)

    return logger


def ellipsoid_radius(lat: float) -> float:
    """
    Compute distance to the center of the ellipsoid for a given geocentric latitude.

    Parameters
    ----------
    lat : float
        Geocentric latitude [radians].

    Returns
    -------
    r : float
        Distance from ellipsoid center [m]
    """
    radius = get_constant("earths_radius_iers")
    flattening = get_constant("earths_flattening_iers")

    a = radius * np.cos(lat)
    b = (radius - radius * flattening) * np.sin(lat)

    r = np.sqrt(a ** 2 + b ** 2)

    return r


def normal_gravity(lat: float, height_above_geoid: float) -> float:
    """
    Compute normal gravity in the exterior space.

    Parameters
    ----------
    lat : float
        Geocentric latitude [radians].
    height_above_geoid: float
        Height above the geoid in m
    Returns
    -------
    g_norm : float
        normal gravity dependent on latitude and height [m]
    """
    # Normal gravity at equator and pole
    g_equator = get_constant('standard_gravity_acceleration_equator')
    g_pole = get_constant('standard_gravity_acceleration_pole')

    # 1. Gravity flattening
    beta = (g_pole - g_equator) / g_equator

    # 2. Normal gravity on the ellipsoid
    g_norm_ellip = g_equator * (1.0 + beta * (np.sin(lat) ** 2))

    # 3. Ratio of centrifugal acceleration to normal gravity at equator
    rotation_rate = get_constant('earths_rotation_rate_grs80')
    radius_earth = get_constant('earths_radius_iers')
    m = (rotation_rate ** 2 * radius_earth) / g_equator

    # 4. Taylor series expansion
    deriv1 = -2.0 * g_norm_ellip / radius_earth * (
        1.0 + radius_earth + m - 2.0 * radius_earth * (np.cos(lat) ** 2))
    deriv2 = 6.0 * g_norm_ellip / (radius_earth ** 2)

    # 5. Normal gravity in exterior space
    g_norm = g_norm_ellip + deriv1 * height_above_geoid + deriv2 * height_above_geoid  # <-- Fortran has "+ deriv2*h"
    return g_norm


def datetime_to_date_float(date_input):
    """
    Convert a date or datetime object (or list/array of them) to a float representing the decimal year format.

    Parameters:
    ----------
    date_input : datetime.date, datetime.datetime, list, or numpy.ndarray
        A single datetime object or a list/array of datetime.date or datetime.datetime objects.

    Returns:
    -------
    float or numpy.ndarray
        A float or NumPy array of floats representing the date(s) in decimal year format.
        Example: 2025-07-01 → 2025.4986
    """

    def to_float(d):
        year = d.year
        day_of_year = d.timetuple().tm_yday
        days_in_year = 366 if calendar.isleap(year) else 365
        return year + (day_of_year - 1) / days_in_year

    if isinstance(date_input, (list, np.ndarray)):
        return np.array([to_float(d) for d in date_input])
    else:
        return to_float(date_input)


def date_float_to_datetime(float_input):
    """
    Convert a float or list/array of floats in decimal year format back to a datetime.date object.

    Parameters:
    ----------
    float_input : float, list, or numpy.ndarray
        A single float or a list/array of floats representing the fractional year.
        Example: 2025.4986 → ~2025-07-01

    Returns:
    -------
    dat.date or numpy.ndarray
        A dt.date object (or NumPy array of them) corresponding to the float input.
        The result is rounded to the nearest calendar day.
    """

    def from_float(f):
        year = int(f)
        fraction = f - year
        days_in_year = 366 if calendar.isleap(year) else 365
        day_of_year = int(round(fraction * days_in_year)) + 1
        return dt.date(year, 1, 1) + dt.timedelta(days=day_of_year - 1)

    if isinstance(float_input, (list, np.ndarray)):
        return np.array([from_float(f) for f in float_input])
    else:
        return from_float(float_input)


def datetime_from_nc_time(time_values: Union[np.ndarray, list, float], time_attributes: Dict) \
        -> Union[np.ndarray, dt.date]:
    """
    Return the time variable read from a netcdf file in common datetime format.

    Parameters
    ----------
    time_values(Union[np.ndarray, list, float]): Either array, list, or float of the time value(s)
    time_attributes (Dict): Attribute list returned by read_nc function of the time variable

    Returns
    -------
    array of or single datetime object

    """

    def transform(time_value: float, time_attributes: Dict) -> dt.date:
        if 'days since' in time_attributes['units']:
            time_units_split = re.split(r' |-|T', time_attributes['units'])
            start_date = dt.date(int(time_units_split[2]), int(time_units_split[3]), int(time_units_split[4]))
            date = start_date + dt.timedelta(int(time_value))
        elif 'day as %Y%m%d.%f' in time_attributes['units']:
            year_t = int(np.floor(time_value / 10000))
            month_t = int(np.floor((time_value - year_t * 10000) / 100))
            day_t = int(np.floor((time_value - year_t * 10000 - month_t * 100)))
            date = dt.date(year_t, month_t, day_t)
        else:
            raise ValueError('Unknown time definition in netcdf file. '
                             'Only "days since refdate" and "day as %Y%m%d.%f" covered')
        return date

    if isinstance(time_values, (list, np.ndarray)):
        return np.array([transform(f, time_attributes) for f in time_values])
    else:
        return transform(time_values, time_attributes)


def dates_to_days_since_ref(dates, ref: str = "2002-04-18") -> np.ndarray:
    """Convert a sequence of dates into days since a reference date.

    Parameters
    ----------
    dates : sequence of datetime.date or datetime.datetime
        The dates to convert.
    ref : str, optional
        Reference date in ISO format (YYYY-MM-DD). Default is "2002-04-18".

    Returns
    -------
    np.ndarray
        Array of days since the reference date.
    """
    ref_date = dt.datetime.strptime(ref, "%Y-%m-%d").date()
    return np.array([(d.date() if isinstance(d, dt.datetime) else d - ref_date).days
                     if isinstance(d, (dt.datetime, dt.date)) else None
                     for d in dates])


def standardize_lat_lon_grid(
    longitudes=None,
    latitudes=None,
    grid: Union[Grid2DObject, Grid3DObject, None] = None,
    target_lon_format: str = "[-180, 180]",
    target_lat_order: str = "ascending"
):
    """
    Check and reformat longitude, latitude, and optionally associated grids.

    This function supports Grid2DObject (lat, lon) and Grid3DObject
    (time, lat, lon) and ensures their longitude and latitude definitions
    follow the desired conventions.

    Parameters
    ----------
    longitudes : array-like
        1D array of longitude values (can be in 0–360 or -180–180 format).
    latitudes : array-like
        1D array of latitude values (can be in 90 to -90 or -90 to 90 format).
    grid : Grid2DObject or Grid3DObject, optional
        The grid of values aligned with lat/lon. If None, only coordinates
        are standardized.
    target_lon_format : str, optional
        Desired longitude format:
        - "[-180, 180]" (default)
        - "[0, 360]"
    target_lat_order : str, optional
        Desired latitude order:
        - "ascending"  → from -90 to 90 (default)
        - "descending" → from 90 to -90

    Returns
    -------
    tuple
        If grid is None:
            (longitudes_fixed, latitudes_fixed)
        If grid is Grid2DObject:
            Grid2DObject with updated coords and grid
        If grid is Grid3DObject:
            Grid3DObject with updated coords and grid

    Notes
    -----
    - Longitude values are wrapped if needed to match the target format.
    - Grid is rearranged accordingly along longitude and/or latitude axes.
    - Latitude arrays are flipped if their order does not match the target.
    """
    longitudes = np.array(longitudes)
    latitudes = np.array(latitudes)

    grid_fixed = None
    dates = None
    if isinstance(grid, Grid2DObject):
        grid_fixed = np.array(grid.grid)
    elif isinstance(grid, Grid3DObject):
        grid_fixed = np.array(grid.grid)
        dates = grid.dates

    # --- Fix longitude range ---
    if target_lon_format == "[0, 360]":
        longitudes_fixed = np.mod(longitudes, 360)
    elif target_lon_format == "[-180, 180]":
        longitudes_fixed = ((longitudes + 180) % 360) - 180
    else:
        raise ValueError(
            "Invalid target_lon_format. Use '[0, 360]' or '[-180, 180]'."
        )

    # Sort longitudes and rearrange grid accordingly
    sort_idx = np.argsort(longitudes_fixed)
    longitudes_fixed = longitudes_fixed[sort_idx]
    if grid_fixed is not None:
        if grid_fixed.ndim == 2:
            grid_fixed = grid_fixed[:, sort_idx]
        elif grid_fixed.ndim == 3:
            grid_fixed = grid_fixed[:, :, sort_idx]

    # --- Fix latitude order ---
    lat_is_descending = latitudes[0] > latitudes[-1]
    if target_lat_order == "ascending" and lat_is_descending:
        latitudes_fixed = np.flip(latitudes, axis=0)
        if grid_fixed is not None:
            grid_fixed = np.flip(grid_fixed, axis=1 if grid_fixed.ndim == 3 else 0)
    elif target_lat_order == "descending" and not lat_is_descending:
        latitudes_fixed = np.flip(latitudes, axis=0)
        if grid_fixed is not None:
            grid_fixed = np.flip(grid_fixed, axis=1 if grid_fixed.ndim == 3 else 0)
    else:
        latitudes_fixed = latitudes

    # --- Return result ---
    if grid is None:
        return longitudes_fixed, latitudes_fixed
    if isinstance(grid, Grid2DObject):
        return Grid2DObject(grid_fixed, longitudes_fixed, latitudes_fixed)
    if isinstance(grid, Grid3DObject):
        return Grid3DObject(grid_fixed, dates, longitudes_fixed, latitudes_fixed)

    raise TypeError("grid must be Grid2DObject, Grid3DObject, or None")


def land_ocean_mask_buffer(logger: logging.Logger, lo_mask: Grid2DObject, buffer: float) -> Grid2DObject:
    """
    Produce buffered land-ocean mask.

    Parameters
    ----------
    logger: Logger, logger object to log the error messages
    lo_mask (Grid2DObject): Mask of the land (1 or True) and ocean (0 or False)
    buffer (float): Buffer (in km) around the coast, >=0

    Returns
    -------
    lo_masked_buffered (Grid2DObject): Land ocean mask with extended land of buffer size,
                                       land (1 or True) and ocean (0 or False)

    """
    if buffer < 0:
        message = f'Buffer set to {buffer}, but needs to be >=0.'
        logger.error(message)
        raise ValueError(message)

    # --- Prepare coordinate mesh ---
    lon2d, lat2d = np.meshgrid(lo_mask.lon, lo_mask.lat)

    # --- Extract land and ocean coordinates ---
    land_idx = np.where(lo_mask.grid == 1)
    ocean_idx = np.where(lo_mask.grid == 0)
    land_points = np.column_stack((lat2d[land_idx], lon2d[land_idx]))
    ocean_points = np.column_stack((lat2d[ocean_idx], lon2d[ocean_idx]))

    # --- Convert to 3D Cartesian coordinates (for great-circle distance) ---
    R = get_constant('earths_radius_iers') / 1000  # Earth radius in km

    def _sph2xyz(lat, lon):
        deg2rad = get_constant('deg_2_rad')
        lat, lon = lat * deg2rad, lon * deg2rad
        x = R * np.cos(lat) * np.cos(lon)
        y = R * np.cos(lat) * np.sin(lon)
        z = R * np.sin(lat)
        return np.column_stack((x, y, z))

    land_xyz = _sph2xyz(land_points[:, 0], land_points[:, 1])
    ocean_xyz = _sph2xyz(ocean_points[:, 0], ocean_points[:, 1])

    # --- Build KD-tree for land points in 3D space ---
    tree = cKDTree(land_xyz)

    # --- Query nearest land distance for each ocean point ---
    distances, _ = tree.query(ocean_xyz, k=1)

    # Convert chord distance (in km) to surface distance
    # (Great-circle distance = 2 * R * asin(chord/(2R)))
    great_circle_km = 2 * R * np.arcsin(np.clip(distances / (2 * R), 0, 1))

    # --- Define buffer width ---
    ocean_near_land = great_circle_km <= buffer

    # --- Create buffered mask ---
    lo_masked_buffered = lo_mask.copy(deep=True)
    lo_masked_buffered.grid[ocean_idx[0][ocean_near_land], ocean_idx[1][ocean_near_land]] = 1

    return lo_masked_buffered


def get_eq_filenames(eq_years: List[str]) -> List[str]:
    """
    Return the filenames for the earthquakes specified by their year.

    Parameters
    ----------
    eq_years (List[str]): List collection the years of the earthquakes

    """
    if eq_years is None:
        return []
    folder_resources_eq = os.path.join(path_resources, 'earthquakes')
    year_to_filename = {'2004': os.path.join(folder_resources_eq, 'Sumatra-Andaman_2004.dat'),
                        '2010': os.path.join(folder_resources_eq, 'Maule-Chile_2010.dat'),
                        '2011': os.path.join(folder_resources_eq, 'Tohoku-Oki_2011.dat')}
    return [year_to_filename[year] for year in eq_years]


def global_weighted_sum(grid: Grid2DObject,
                        radius: float = None) -> float:
    """
    Compute the global area weighted sum of input grid.

    Parameters
    ----------
    grid (Grid2DObject: Grid which is summed up weighted by area
    radius (float): Reference radius to use with the area function. Default set to earths_radius from constants

    Returns
    -------
    weighted sum (float)
    """
    if radius is None:
        radius = get_constant('earths_radius_iers')
    area = grid.get_grid_area(radius)
    weighted_sum = np.nansum(area * grid.grid)
    return weighted_sum


def reference_period_2_datetime(ref_period: str) -> np.ndarray[dt.date]:
    """
    Convert string to datetime for reference period.

    Parameters
    ----------
    ref_period (str): as provided from the config file

    Returns
    -------
    np.ndarray: reference period given as array of datetime objects

    """
    # Pattern for a single month: "YYYY/MM"
    single_pattern = re.compile(r"^(\d{4})/(\d{2})$")
    # Pattern for a range: "YYYY/MM-YYYY/MM"
    range_pattern = re.compile(r"^(\d{4})/(\d{2})-(\d{4})/(\d{2})$")

    m_single = single_pattern.fullmatch(ref_period)
    if m_single:
        year = int(m_single.group(1))
        month = int(m_single.group(2))
        return np.array([dt.date(year, month, 15)])

    m_range = range_pattern.fullmatch(ref_period)
    if m_range:
        year1 = int(m_range.group(1))
        month1 = int(m_range.group(2))
        year2 = int(m_range.group(3))
        month2 = int(m_range.group(4))
        return np.array([dt.date(year1, month1, 15), dt.date(year2, month2, 15)])
    return None
