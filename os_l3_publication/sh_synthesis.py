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
    """Translation of sh synthese function."""

    # get constants
    mean_earth_density = get_constant("PPROEARTH")
    water_density = get_constant("PPROWATER")
    earth_radius = get_constant('PPAIERS')
    gravity = get_constant('PPGEARTH')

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
        for l in range(l_max + 1):
            mat_cosm[l, i] = np.cos(l * lami[i])
            mat_sinm[l, i] = np.sin(l * lami[i])

    # 2. Legendre functions
    polynomials = legendre(lmax=l_max, lat_rows=je, sin_lat=sinj)

    # 4. matrix factor
    mat_fact = np.zeros(l_max + 1)
    for l in range(l_max + 1):
        mat_fact[l] = (2 * l + 1) / (1.0 + love_numbers["k"])
        mat_fact[l] *= earth_radius * mean_earth_density / 3.0 / water_density

    # 5. approximation
    mat_appr = np.ones((l_max + 1, je))
    if ref_surface == "spherical":
        mat_appr[:, :] = 1.0
    elif ref_surface == "ellipsoidal":
        for j in range(je):
            lat_rad = int(lat[j] * rad)
            ellip = ellipsoid_radius(lat_rad)
            for l in range(l_max + 1):
                mat_appr[l, j] = (earth_radius / ellip) ** (l + 2)

    # 6. geographical loop
    global_grid = np.zeros((l_max + 1, je))
    for j in range(je):
        mat_PNMdC = cos_coeff[:l_max + 1, :l_max + 1] * polynomials[:, :, j]
        mat_PNMdS = sin_coeff[:l_max + 1, :l_max + 1] * polynomials[:, :, j]

        mat_term1 = mat_PNMdC @ mat_cosm
        mat_term2 = mat_PNMdS @ mat_sinm

        global_grid[:, j] = (mat_fact * mat_appr[:, j]) @ (mat_term1 + mat_term2)

    return global_grid
