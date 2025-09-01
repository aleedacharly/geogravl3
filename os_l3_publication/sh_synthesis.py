# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Module to do shs synth."""

import numpy as np
from os_l3_publication.legendre import legendre
from os_l3_publication.utils import get_constant, ellipsoid_radius


def sh_synthesis(
        sin_coeff: np.ndarray,
        cos_coeff: np.ndarray,
        gridinfo: dict,
        love_numbers: dict,
        l_max: int = 96,
        ref_surface="spherical") -> np.ndarray:
    """
    Perform Spherical Harmonic (SH) synthesis.

    Compute a global grid of values based on the
    provided SH coefficients, grid information, and additional parameters.

    This function calculates the geographical distribution of a spherical harmonic field using
    the SH coefficients for sine and cosine terms, grid configuration, and Love numbers. It
    supports spherical or ellipsoidal reference surfaces for the final computations.

    Parameters:
        sin_coeff (np.ndarray): Sine coefficients for spherical harmonics, a 2D array.
        cos_coeff (np.ndarray): Cosine coefficients for spherical harmonics, a 2D array.
        gridinfo (dict): Information regarding the geographical grid, containing keys like
            'xfirst', 'xsize', 'xinc', 'yfirst', 'ysize', 'yinc'.
        love_numbers (dict): Dictionary of Love number series, where 'k' corresponds to the
            relevant series of Love numbers up to degree l_max.
        l_max (int): Maximum spherical harmonic degree to consider. Defaults to 96.
        ref_surface (str): Reference surface for computations, either "spherical" or
            "ellipsoidal". Defaults to "spherical".

    Returns:
        np.ndarray: A 2D array (global grid) containing the synthesized geographical values.
    """
    # get constants
    mean_earth_density = get_constant("PPROEARTH")
    water_density = get_constant("PPROWATER")
    earth_radius = get_constant('PPAIERS')

    lon = gridinfo["xfirst"] + np.arange(gridinfo["xsize"]) * gridinfo["xinc"]
    lat = gridinfo["yfirst"] + np.arange(gridinfo["ysize"]) * gridinfo["yinc"]

    rad = np.pi / 180.0
    ie = len(lon)
    je = len(lat)

    # 1. trig functions
    sinj = np.zeros(je)
    for j in range(je):
        sinj[j] = np.sin(lat[j] * rad)

    lami = np.zeros(ie)
    for i in range(ie):
        lami[i] = lon[i] * rad

    mat_cosm = np.zeros((l_max + 1, ie))
    mat_sinm = np.zeros((l_max + 1, ie))
    for i in range(ie):
        for l_var in range(l_max + 1):
            mat_cosm[l_var, i] = np.cos(l_var * lami[i])
            mat_sinm[l_var, i] = np.sin(l_var * lami[i])

    # 2. Legendre functions
    polynomials = legendre(lmax=l_max, lat_rows=je, sin_lat=sinj)

    # 4. matrix factor
    mat_fact = np.zeros(l_max + 1)
    for l_var in range(l_max + 1):
        mat_fact[l_var] = (2 * l_var + 1) / (1.0 + love_numbers["k"][l_var])
        mat_fact[l_var] *= earth_radius * mean_earth_density / 3.0 / water_density

    # 5. approximation
    mat_appr = np.ones((l_max + 1, je))
    if ref_surface == "spherical":
        mat_appr[:, :] = 1.0
    elif ref_surface == "ellipsoidal":
        for j in range(je):
            lat_rad = int(lat[j] * rad)
            ellip = ellipsoid_radius(lat_rad)
            for l_var in range(l_max + 1):
                mat_appr[l_var, j] = (earth_radius / ellip) ** (l_var + 2)

    # 6. geographical loop
    global_grid = np.zeros((ie, je))
    for j in range(je):
        mat_PNMdC = cos_coeff[:l_max + 1, :l_max + 1] * polynomials[:, :, j]
        mat_PNMdS = sin_coeff[:l_max + 1, :l_max + 1] * polynomials[:, :, j]

        mat_term1 = mat_PNMdC @ mat_cosm
        mat_term2 = mat_PNMdS @ mat_sinm

        a = mat_fact * mat_appr[:, j]
        b = mat_term1 + mat_term2

        global_grid[:, j] = a @ b

    return global_grid
