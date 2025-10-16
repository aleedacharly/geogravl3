# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Module to do Spherical Harmonic (SH) analysis."""
from logging import Logger

import numpy as np

from ...utils.utils import get_constant
from ...datamodels.grids import Grid3DObject
from ...datamodels.shc import SHObject
from .legendre import legendre


def sh_analysis(
        logger: Logger,
        grid: Grid3DObject,
        *,
        love_numbers: dict,
        n_max: int = None) -> list[SHObject]:
    """
    Do the spherical harmonic analysis of the gridded input data.

    Parameters
    ----------
    grid (Grid3DObject): Input grid of ewh to be converted to sh coefficients
    love_numbers (dict): Dictionary of Love number series, where 'k' corresponds to the
        relevant series of Love numbers up to degree l_max.
    n_max (int): Maximum spherical harmonic degree to consider. If None, max degree is set to 90.
        Raises ValueError if negative or zero

    Returns
    -------
    object spherical harmonic coefficients stored in a list of SHObjects
    """
    # # read orography file
    # orography_nc = read_nc(orography_file)
    # orthometric_height = orography_nc['reference_geopotential']['value']
    #
    # # geometric distance from Center_of_Earth to reference ellipsoid
    # rad = get_constant('deg_2_rad')
    # ellips_radius_lat = np.array([ellipsoid_radius(lat * rad) for lat in grid.lat])
    #
    # ellips_radius = ellipsoid_radius(45 * rad)
    #
    # # normal gravity at geometric height above ellipsoid
    # normal_gravity_lat = np.array([normal_gravity(grid.lat[i] * rad,
    #                                               orthometric_height[i,j])
    #                                for i in range(grid.nlat)
    #                                for j in range(grid.nlon)])
    #
    # # scaling factor
    # matrix_quotient = (ellips_radius_lat[:, np.newaxis] + orthometric_height) / ellips_radius
    #
    # powers = 2 + np.arange(n_max + 1)[:, np.newaxis, np.newaxis]  # shape (n_max+1, 1, 1)
    # factor_degree = matrix_quotient[np.newaxis, :, :] ** powers
    message = f"n_max has to be a positive integer, but is {n_max}."
    if n_max is None:
        n_max = 90
    if n_max <= 0:

        logger.error(message)
        raise ValueError(message)
    if not isinstance(n_max, int):
        logger.error(message)
        raise ValueError(message)

    # convert units of input grid to unit less grid
    R_earth = get_constant('earths_radius_iers')
    rho_water = get_constant('water_density')
    G = get_constant('gravitational_constant_iers')
    GM = get_constant('geocentric_gravitational_constant_iers')

    factor = (4 * np.pi * R_earth ** 2 * rho_water) / (GM / G)
    grid.grid *= factor

    # Get area for each grid cell
    area = grid.get_grid_area()
    area_globe = 4 * np.pi * get_constant('earths_radius_iers') ** 2

    # trigonometric functions
    rad = get_constant('deg_2_rad')
    sinj = np.sin(grid.lat * rad).astype(np.float64)
    lon_rad = grid.lon * rad

    # Precompute trigonometric matrices (vectorized) ---
    m = np.arange(n_max + 1)[:, None]  # (n_max+1, 1)
    mat_cosm = np.cos(m * lon_rad)  # (n_max+1, nlon)
    mat_sinm = np.sin(m * lon_rad)  # (n_max+1, nlon)

    # Legendre polynomials
    polynomials = legendre(lmax=n_max, lat_rows=grid.nlat, sin_lat=sinj)

    # loop over time
    logger.info('Do SH Analysis ....')
    list_cnm_snm = []
    for t in range(grid.ntime):
        grid_t = grid.grid[t, :, :] * area / area_globe
        C = np.zeros((n_max + 1, n_max + 1))
        S = np.zeros((n_max + 1, n_max + 1))

        # Vectorized longitude integration ---
        # For each latitude, project onto cosine/sine of longitudes
        for i_lat in range(grid.nlat):
            f_lat = grid_t[i_lat, :]  # (nlon,)
            # compute harmonic coefficients along longitude in one step
            cos_proj = mat_cosm @ f_lat  # (n_max+1,)
            sin_proj = mat_sinm @ f_lat  # (n_max+1,)

            # Accumulate over latitude
            # Broadcast cos_proj/sin_proj over degree dimension
            C += polynomials[:, :, i_lat] * cos_proj[:, None]
            S += polynomials[:, :, i_lat] * sin_proj[:, None]

        # Apply Love number scaling (vectorized) ---
        k = np.asarray(love_numbers["k"])
        deg = np.arange(n_max + 1)
        scale = (k[:n_max + 1] + 1) / (2 * deg + 1)
        scale[0] = 0.0  # avoid divide by zero for deg=0 if needed

        cnm = C * scale[:, None]
        snm = S * scale[:, None]

        # Mask out invalid (i_ord > i_deg) entries if needed
        cnm = np.tril(cnm)
        snm = np.tril(snm)
        list_cnm_snm.append(SHObject(date=grid.dates[t], cnm=cnm, snm=snm))

    return list_cnm_snm
