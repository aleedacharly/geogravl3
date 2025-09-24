# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Module to do Spherical Harmonic (SH) synthesis."""

import numpy as np
from os_l3_publication.grid_objects import Grid3DObject
from os_l3_publication.io import SHObject
from os_l3_publication.legendre import legendre
from os_l3_publication.utils import get_constant, ellipsoid_radius


def sh_synthesis(
        shc: list[SHObject],
        gridinfo: dict,
        love_numbers: dict,
        n_max: int = None,
        ref_surface="spherical") -> Grid3DObject:
    """
    Perform Spherical Harmonic (SH) synthesis.

    Compute a global grid of values based on the
    provided SH coefficients, grid information, and additional parameters.

    This function calculates the geographical distribution of a spherical harmonic field using
    the SH coefficients for sine and cosine terms, grid configuration, and Love numbers. It
    supports spherical or ellipsoidal reference surfaces for the final computations.

    Parameters:
        shc : spheric harmonic coefficients stored in a list of SHObjects
        gridinfo (dict): Information regarding the geographical grid, containing keys like
        'xfirst', 'xsize', 'xinc', 'yfirst', 'ysize', 'yinc'.
        love_numbers (dict): Dictionary of Love number series, where 'k' corresponds to the
        relevant series of Love numbers up to degree l_max.
        n_max (int): Maximum spherical harmonic degree to consider. If None, max degree is read from data.
        ref_surface (str): Reference surface for computations, either "spherical" or
        "ellipsoidal". Defaults to "spherical".

    Returns:
        grid (Grid3DObject): (global) grid containing the synthesized geographical values.
    """
    # Get max Degree, n_max
    if n_max is None:
        n_max = shc[0].get_max_degree()

    # get number of time steps
    n_time = len(shc)

    # get constants
    mean_earth_density = get_constant("earths_density")
    water_density = get_constant("water_density")

    lon = gridinfo["xfirst"] + np.arange(gridinfo["xsize"]) * gridinfo["xinc"]
    lat = gridinfo["yfirst"] + np.arange(gridinfo["ysize"]) * gridinfo["yinc"]

    rad = get_constant('deg_2_rad')
    num_longitudes = len(lon)
    num_latitudes = len(lat)

    # 1. trigonometric functions
    sinj = np.sin(lat * rad).astype(np.float64)
    lon_rad = lon * rad

    mat_cosm = np.zeros((n_max + 1, num_longitudes))
    mat_sinm = np.zeros((n_max + 1, num_longitudes))
    for i in range(num_longitudes):
        for n in range(n_max + 1):
            mat_cosm[n, i] = np.cos(n * lon_rad[i])
            mat_sinm[n, i] = np.sin(n * lon_rad[i])

    # 2. Legendre polynomials
    polynomials = legendre(lmax=n_max, lat_rows=num_latitudes, sin_lat=sinj)

    # 4. matrix factor
    mat_fact = np.zeros(n_max + 1)

    reflat = 0
    if ref_surface == "ellipsoidal":
        reflat = 45 * rad
    ellips_radius = ellipsoid_radius(reflat)
    factor = ellips_radius * mean_earth_density / 3.0 / water_density
    for n in range(n_max + 1):
        lln = love_numbers["k"][n] + 1
        mat_fact[n] = (2 * n + 1) / lln
        mat_fact[n] *= factor

    # 5. approximation
    mat_appr = np.ones((n_max + 1, num_latitudes))

    if ref_surface == "ellipsoidal":
        for j in range(num_latitudes):
            lat_rad = float(lat[j] * rad)
            ellip = ellipsoid_radius(lat_rad)
            for n in range(n_max + 1):
                mat_appr[n, j] = (ellips_radius / ellip) ** (n + 2)

    print('Do SH Synthesis ....')
    # 6. Time loop
    grid = np.zeros((n_time, num_latitudes, num_longitudes))
    for t, shc_t in enumerate(shc):
        print(f'Processing timestep {t} of {n_time}')
        cnm = shc_t.cnm
        snm = shc_t.snm
        # 7. geographical loop
        for j in range(num_latitudes):
            mat_PNMdC = cnm * polynomials[:, :, j]
            mat_PNMdS = snm * polynomials[:, :, j]
            mat_term1 = mat_PNMdC @ mat_cosm
            mat_term2 = mat_PNMdS @ mat_sinm

            a = mat_fact * mat_appr[:, j]
            b = mat_term1 + mat_term2

            grid[t, j, :] = a @ b
    output_grid = Grid3DObject(grid=grid, dates=np.array([shc_t.date for shc_t in shc]), lon=lon, lat=lat)
    return output_grid
