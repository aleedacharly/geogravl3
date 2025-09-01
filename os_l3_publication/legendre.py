# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Module to handle Legendre polynomials."""

import numpy as np


def legendre(lmax: int, lat_rows: int, sin_lat: np.ndarray) -> np.ndarray:
    """
    Compute fully normalized associated Legendre polynomials.

    Parameters
    ----------
    lmax : int
        Maximum spherical harmonic degree.
    lat_rows : int
        Number of nodal rows in latitude.
    sin_lat : np.ndarray
        Array of sin(latitude) values, shape (lat_rows,).

    Returns
    -------
    np.ndarray
        Fully normalized associated Legendre functions with shape
        (lmax+1, lmax+1, lat_rows), where result[l, m, j] = P̄_l^m(sin_lat[j]).
    """
    polynomials = np.zeros((lmax + 1, lmax + 1, lat_rows), dtype=np.float64)

    for j in range(lat_rows):
        z = float(sin_lat[j])
        pp = legendre_normalized(lmax=lmax, z=z)
        polynomials[:, :, j] = pp

    return polynomials


def legendre_normalized(lmax: int, z: float) -> np.ndarray:
    """
    Calculate legendre polynomials.

    Fully normalized associated Legendre functions P̄_l^m(z)
    up to degree lmax (geophysical convention, no rescaling).

    Parameters
    ----------
    lmax : int
        Maximum degree.
    z : float
        Argument, cos(colatitude) or sin(latitude), must be in [-1, 1].

    Returns
    -------
    np.ndarray
        Shape (lmax+1, lmax+1), where result[l_var, m] = P̄_l^m(z).
        Entries with m > l_var are zero.
    """
    if abs(z) > 1.0:
        raise ValueError("z must be in [-1, 1]")

    p = np.zeros((lmax+1, lmax+1), dtype=np.float64)
    u = np.sqrt(max(0.0, 1.0 - z*z))

    # m = 0 base cases
    p[0, 0] = 1.0
    if lmax == 0:
        return p
    p[1, 0] = np.sqrt(3.0) * z

    # recursion for m = 0
    for l_var in range(2, lmax+1):
        p[l_var, 0] = ((2*l_var-1)/l_var) * z * p[l_var-1, 0] - ((l_var-1)/l_var) * p[l_var-2, 0]

    # recursion for m >= 1
    for m in range(1, lmax+1):
        # P(m,m)
        p[m, m] = (2*m-1)/np.sqrt(2*m) * u * p[m-1, m-1]

        # P(m+1,m)
        if m < lmax:
            p[m+1, m] = z * np.sqrt(2*m+3) * p[m, m]

        # P(l_var,m), l_var > m+1
        for l_var in range(m+2, lmax+1):
            p[l_var, m] = ((2*l_var-1)/np.sqrt((l_var+m)*(l_var-m))) * z * p[l_var-1, m] \
                      - np.sqrt(((l_var+m-1)*(l_var-m-1))/((l_var+m)*(l_var-m)*(2*l_var-3))) * p[l_var-2, m]

    return p
