# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Module to do Spherical Harmonic (SH) analysis."""
from logging import Logger

import numpy as np

from ...utils.utils import get_constant, ellipsoid_radius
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
    logger (Logger): Logger object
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
    rho_water = get_constant('water_density')
    rho_earth = get_constant('earths_density')

    # Precompute constants
    ellips_radius = ellipsoid_radius(45 * get_constant('deg_2_rad'))
    # For the analysis, the grid must be converted to a unitless gravitational potential anomaly.
    # Scaling factor for that is s = 3*rho_water / (rho_earth * ellips_radius * (2l+1)).
    # 'factor' is the degree-independant component of that conversion.
    factor = (3.0 * rho_water)/(ellips_radius * rho_earth)
    grid.grid *= factor

    # Get area for each grid cell
    area = grid.get_grid_area(ellips_radius)
    # area_globe = 4 * np.pi * get_constant('earths_radius_iers') ** 2
    area_globe = 4 * np.pi * ellips_radius ** 2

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
    list_cnm_snm = []
    k = np.asarray(love_numbers["k"])
    for t in range(grid.ntime):
        grid_t = grid.grid[t, :, :] * area / area_globe

        deg = np.arange(n_max + 1)
        scale = (k[:n_max + 1] + 1) / (2 * deg + 1)

        # --- Step 1: integrate over longitude (fastest dimension)
        # shape after: (m, nlat)
        lon_cos = mat_cosm @ grid_t.T  # (m, nlat)
        lon_sin = mat_sinm @ grid_t.T  # (m, nlat)

        # --- Step 2: apply polynomials and integrate over latitude
        # Align (n, m, i) with (m, i)
        cnm = np.zeros((n_max + 1, n_max + 1))
        snm = np.zeros((n_max + 1, n_max + 1))

        # Broadcast correctly: lon_cos[m, nlat] -> (l, m, nlat)
        lon_cos_exp = lon_cos[None, :, :]
        lon_sin_exp = lon_sin[None, :, :]

        # Multiply and sum over latitude (axis=2)
        cnm = scale[:, None] * np.sum(polynomials[:n_max + 1, :n_max + 1, :] * lon_cos_exp[:, :n_max + 1, :], axis=2)
        snm = scale[:, None] * np.sum(polynomials[:n_max + 1, :n_max + 1, :] * lon_sin_exp[:, :n_max + 1, :], axis=2)

        # above is vectorized from of:
        # cnm = np.zeros((n_max + 1, n_max + 1))
        # snm = np.zeros((n_max + 1, n_max + 1))
        #
        # for n in range(n_max+1):
        #     for m in range(n+1):
        #         c = 0
        #         s = 0
        #         for i in range(grid.nlat):
        #             for j in range(grid.nlon):
        #                 c += scale[n] * grid_t[i,j] * polynomials[n, m, i] * mat_cosm[m,j]
        #                 s += scale[n] * grid_t[i, j] * polynomials[n, m, i] * mat_sinm[m,j]
        #         cnm[n, m] = c
        #         snm[n, m] = s

        # Mask out invalid (i_ord > i_deg) entries if needed
        cnm = np.tril(cnm)
        snm = np.tril(snm)
        list_cnm_snm.append(SHObject(date=grid.dates[t], cnm=cnm, snm=snm))

    return list_cnm_snm
