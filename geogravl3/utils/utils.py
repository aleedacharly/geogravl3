# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Utils module."""

import logging
import os
import sys
from pathlib import Path

import numpy as np

from ..processing.global_constants import constants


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


def create_logger(logging_dir: str, logging_level: str = 'INFO') -> logging.Logger:
    """
    Create and configure a logger based on the provided configuration.

    Parameters:
        logging_dir (str): Directory where to create the log file.
        logging_level (str): logging level to use

    Returns:
        logging.Logger: Configured logger instance.
    """
    logging_level = logging.getLevelName(logging_level)
    log_formatter = logging.Formatter("[%(levelname)-5.5s]  %(message)s")
    logger = logging.getLogger(__name__)
    logger.handlers.clear()  # Avoid duplicate logs if this is called multiple times

    os.makedirs(logging_dir, exist_ok=True)
    file_handler = logging.FileHandler(f"{logging_dir}/geogravl3_logfile.log", mode="w")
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
    logger = logging.getLogger('test_logger')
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

    radius_equator = radius * np.cos(lat)
    radius_polar = (radius - radius * flattening) * np.sin(lat)

    r = np.sqrt(radius_equator ** 2 + radius_polar ** 2)

    return r


def normal_gravity(lat: float, height_above_geoid: float) -> float:
    """
    Compute normal gravity at geocentric latitude with a height expansion.

    Parameters
    ----------
    lat : float
        Geocentric latitude [radians].
    height_above_geoid : float
        Height above the geoid [m].

    Returns
    -------
    float
        Normal gravity [m/s^2].

    Notes
    -----
    On the ellipsoid, we use a simple latitude dependence via beta.
    Height dependence uses the classic series:
      dy/dh|0 = -(2ya) [1 + flattening + centrifugal_ratio - 2 flattening sin^2(lat)],
      d²y/dh²|0 = 3y/a².
    """
    # 0) constants
    g_equator = get_constant("standard_gravity_acceleration_equator")   # m/s^2
    g_pole = get_constant("standard_gravity_acceleration_pole")      # m/s^2
    radius_equator = get_constant("earths_radius_iers")                       # m (semi-major axis)
    flattening = get_constant("earths_flattening_iers")  # (radius_equator-radius_polar)/radius_equator (dimensionless)
    omega_rotation_rate = get_constant("earths_rotation_rate_grs80")               # rad/s

    # 1) latitude dependence on ellipsoid (simple beta form)
    beta = (g_pole - g_equator) / g_equator
    g_norm_ellip = g_equator * (1.0 + beta * (np.sin(lat) ** 2))         # m/s^2

    # 2) centrifugal ratio at equator (dimensionless)
    centrifugal_ratio = (omega_rotation_rate ** 2) * radius_equator / g_equator

    # 3) height derivatives at h = 0
    deriv1 = -(2.0 * g_norm_ellip / radius_equator) * (1.0 + flattening +
                                                       centrifugal_ratio - 2.0 * flattening * (np.sin(lat) ** 2))
    deriv2 = 3.0 * g_norm_ellip / (radius_equator ** 2)

    # 4) Taylor series to O(h^2)
    h = height_above_geoid
    g_norm = g_norm_ellip + deriv1 * h + 0.5 * deriv2 * (h ** 2)         # (note 0.5 on h^2 term)

    return float(g_norm)


def periodic_lon_index(i: int, nlon: int, is_global: bool) -> int | None:
    """
    Periodic longitude indexing for regular grids.

    Parameters
    ----------
    i : int
        Candidate index (can be outside [0, nlon-1]).
    nlon : int
        Number of longitude samples.
    is_global : bool
        If True, wrap module nlon. If False, return None for out-of-range.

    Returns
    -------
    int | None
        Wrapped index or None if regional and out of bounds.
    """
    if is_global:
        return i % nlon
    if 0 <= i < nlon:
        return i
    return None


def spherical_distance(
    lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float, radius_m: float
) -> tuple[float, float]:
    """
    Great-circle distance on a sphere (SI).

    Parameters
    ----------
    lat1_deg, lon1_deg, lat2_deg, lon2_deg : float
        Coordinates in degrees.
    radius_m : float
        Sphere radius [m].

    Returns
    -------
    (distance_m, cos_central_angle) : (float, float)
        Distance in meters and cos(central angle) (clamped).
    """
    # degrees -> radians
    lat1 = np.deg2rad(lat1_deg)
    lon1 = np.deg2rad(lon1_deg)
    lat2 = np.deg2rad(lat2_deg)
    lon2 = np.deg2rad(lon2_deg)

    rinvangle = (
        np.sin(lat1) * np.sin(lat2)
        + np.cos(lat1) * np.cos(lat2) * np.cos(lon1 - lon2)
    )
    rinvangle = float(np.clip(rinvangle, -1.0, 1.0))
    return radius_m * float(np.arccos(rinvangle)), rinvangle


def vincenty_distance(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
    radius_equator: float | None = None,
    radius_polar: float | None = None,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    """
    Ellipsoidal geodesic distance via Vincenty's inverse method (meters).

    Parameters
    ----------
    lat1_deg, lon1_deg : float
        Latitude and longitude of point 1 in degrees.
    lat2_deg, lon2_deg : float
        Latitude and longitude of point 2 in degrees.
    radius_equator, radius_polar : float | None
        Semi-major (equatorial) and semi-minor (polar) axes in meters. If None, use constants.
    tol : float
        Convergence tolerance (radians) for the longitude difference.
    max_iter : int
        Maximum iterations.

    Returns
    -------
    float
        Geodesic distance in meters.
    """
    if (lat1_deg == lat2_deg) and (lon1_deg == lon2_deg):
        return 0.0

    if radius_equator is None:
        radius_equator = float(get_constant("earths_radius_iers"))
    if radius_polar is None:
        f_const = float(get_constant("earths_flattening_iers"))
        radius_polar = radius_equator * (1.0 - f_const)

    f = (radius_equator - radius_polar) / radius_equator

    deg_to_rad = np.pi / 180.0
    phi1 = lat1_deg * deg_to_rad
    phi2 = lat2_deg * deg_to_rad
    L = (lon2_deg - lon1_deg) * deg_to_rad

    U1 = np.arctan((1.0 - f) * np.tan(phi1))
    U2 = np.arctan((1.0 - f) * np.tan(phi2))
    sinU1, cosU1 = np.sin(U1), np.cos(U1)
    sinU2, cosU2 = np.sin(U2), np.cos(U2)

    lam = L
    sin_sigma = cos_sigma = sigma = sin_alpha = cos2_alpha = cos2sigma = np.nan

    for _ in range(max_iter):
        sinlam = np.sin(lam)
        coslam = np.cos(lam)

        sin_sigma = np.sqrt(
            (cosU2 * sinlam) ** 2
            + (cosU1 * sinU2 - sinU1 * cosU2 * coslam) ** 2
        )
        if sin_sigma == 0.0:
            return 0.0

        cos_sigma = sinU1 * sinU2 + cosU1 * cosU2 * coslam
        sigma = np.arctan2(sin_sigma, cos_sigma)

        sin_alpha = (cosU1 * cosU2 * sinlam) / sin_sigma
        cos2_alpha = 1.0 - sin_alpha * sin_alpha

        if cos2_alpha == 0.0:
            cos2sigma = 0.0
        else:
            cos2sigma = cos_sigma - 2.0 * sinU1 * sinU2 / cos2_alpha

        C = (f / 16.0) * cos2_alpha * (4.0 + f * (4.0 - 3.0 * cos2_alpha))
        lam_prev = lam
        lam = (
            L
            + (1.0 - C) * f * sin_alpha
            * (sigma + C * sin_sigma * (cos2sigma + C * cos_sigma * (-1.0 + 2.0 * (cos2sigma ** 2))))
        )
        if abs(lam - lam_prev) <= tol:
            break
    # The 'else' belongs to the for-loop: it executes only if no 'break' occurred
    # (i.e., the iteration failed to converge within max_iter).
    else:
        # Fallback: haversine on a reasonable mean radius (meters)
        mean_radius = (2.0 * radius_equator + radius_polar) / 3.0
        dphi = (lat2_deg - lat1_deg) * deg_to_rad
        dlam = (lon2_deg - lon1_deg) * deg_to_rad
        h = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
        return float(2.0 * mean_radius * np.arcsin(np.sqrt(h)))

    u2 = cos2_alpha * (radius_equator * radius_equator - radius_polar * radius_polar) / (radius_polar * radius_polar)
    A = 1.0 + (u2 / 16384.0) * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)))
    B = (u2 / 1024.0) * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)))

    delta_sigma = (
        B * sin_sigma * (
            cos2sigma
            + 0.25 * B * (
                cos_sigma * (-1.0 + 2.0 * (cos2sigma ** 2))
                - (B / 6.0) * cos2sigma * (-3.0 + 4.0 * (sin_sigma ** 2)) * (-3.0 + 4.0 * (cos2sigma ** 2))
            )
        )
    )

    return float(radius_polar * A * (sigma - delta_sigma))


def anisotropy_scaled_distance_m(
    lat_src_deg: float, lon_src_deg: float, lat_tgt_deg: float, lon_tgt_deg: float,
    radius_m: float, flattening: float,
) -> float:
    """
    Spherical great-circle distance scaled for ellipsoidal anisotropy (SI).

    Parameters
    ----------
    lat_src_deg, lon_src_deg, lat_tgt_deg, lon_tgt_deg : float
        Coordinates in degrees.
    radius_m : float
        Local spherical-equivalent radius at source [m].
    flattening : float
        flattening = (radius_equator - radius_polar)/radius_equator (dimensionless).

    Returns
    -------
    float
        Anisotropy-scaled path length [m].
    """
    # Great-circle on a sphere with the provided radius (meters).
    dist_m, _ = spherical_distance(lat_src_deg, lon_src_deg, lat_tgt_deg, lon_tgt_deg, radius_m)
    if dist_m == 0.0:
        return 0.0

    deg2rad = np.pi / 180.0
    lat_s = lat_src_deg * deg2rad
    lon_s = lon_src_deg * deg2rad
    lat_t = lat_tgt_deg * deg2rad
    lon_t = lon_tgt_deg * deg2rad

    s = dist_m / max(radius_m, 1e-16)
    if s == 0.0:
        return dist_m

    rinv = (
        np.sin(lat_t) * np.cos(lat_s)
        - np.cos(lat_t) * np.sin(lat_s) * np.cos(lon_s - lon_t)
    ) / np.sin(s)
    rinv = float(np.clip(rinv, -1.0, 1.0))
    azimut = float(np.arccos(rinv))

    g = 1.0 / ((1.0 - flattening) ** 2) - 1.0
    dist_scale = 1.0 / np.sqrt(1.0 + g * (np.cos(azimut) ** 2))
    return float(dist_m * dist_scale)


def get_resource_dir() -> Path:
    """Return the directory where resources should be loaded from.

    If running inside a source checkout (detected via `.git`), use the
    repository's resource directory. Otherwise, use the cache directory
    ($HOME/.cache/geogravl3/resources).
    """
    # check the environment variable
    GEOGRAVL3_DATA = os.environ.get('GEOGRAVL3_DATA')
    if GEOGRAVL3_DATA:
        return Path(GEOGRAVL3_DATA)

    # geogravl3/utils/__file__
    package_root = Path(__file__).resolve().parents[2]

    if (package_root / ".git").exists() and (package_root / "geogravl3" / "resources").exists():
        # Running from a repo clone
        return package_root / "geogravl3" / "resources"

    # Running from an installed package
    return Path.home() / ".cache" / "geogravl3" / "resources"
