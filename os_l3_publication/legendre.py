# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Module to handle Legendre polynomials."""
import math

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
        (lmax+1, lmax+1, lat_rows), where result[l, m, j] = P̄_lm(sin_lat[j]).
    """
    polynomials = np.zeros((lmax + 1, lmax + 1, lat_rows), dtype=np.float64)

    for j, s in enumerate(sin_lat):
        pp = legendre_normalized(lmax, s)
        for l in range(lmax + 1):
            for m in range(l + 1):
                idx = l * (l + 1) // 2 + m
                polynomials[l, m, j] = pp[idx]

    return polynomials


def legendre_normalized(lmax: int, z: float) -> np.ndarray:
    """
    Calculate legendre polynomials.

    Fully normalized associated Legendre functions P̄_lm(z)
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
    if not -1.0 <= z <= 1.0:
        raise ValueError("z must be in [-1, 1]")

    phase = 1.0
    tiny_scale = 1.0e-280

    # Precompute square roots
    sqr = np.sqrt(np.arange(1, 2 * lmax + 2, dtype=np.float64))

    # Precompute recursion coefficients
    f1 = np.zeros((lmax + 1) * (lmax + 2) // 2, dtype=np.float64)
    f2 = np.zeros_like(f1)

    k = 3
    for l in range(2, lmax + 1):
        k += 1
        f1[k - 1] = sqr[2 * l - 2] * sqr[2 * l] / l
        f2[k - 1] = (l - 1) * sqr[2 * l] / (sqr[2 * l - 4] * l)
        for m in range(1, l - 1):
            k += 1
            dbl_l = 2 * l
            m_plus, m_minus = l + m - 1, l - m - 1
            f1[k - 1] = sqr[dbl_l] * sqr[dbl_l - 2] / (sqr[m_plus] * sqr[m_minus])
            f2[k - 1] = (
                sqr[dbl_l]
                * sqr[m_minus - 1]
                * sqr[m_plus - 1]
                / (sqr[dbl_l - 4] * sqr[m_plus] * sqr[m_minus])
            )
        k += 2



    # Allocate results
    p = np.full((lmax + 1) * (lmax + 2) // 2, np.nan, dtype=np.float64)

    # Base cases P(0,0), P(1,0)
    p[0] = 1.0
    p[1] = sqr[2] * z

    # Recursion for P(l,0)
    k = 1
    for l in range(2, lmax + 1):
        k += l
        p[k] = f1[k] * z * p[k - l] - f2[k] * p[k - 2 * l + 1]

    # General case: P(m,m), P(m+1,m), and P(l,m)
    u = math.sqrt(1.0 - z * z)
    pmm = sqr[1] * tiny_scale
    rescale = 1.0 / tiny_scale
    kstart = 0

    for m in range(1, lmax):
        rescale *= u
        kstart += m + 1
        # P(m,m)
        pmm = phase * pmm * sqr[2 * m] / sqr[2 * m - 1]
        p[kstart] = pmm

        # P(m+1,m)
        k = kstart + m + 1
        p[k] = z * sqr[2 * m + 2] * pmm

        # P(l,m), l >= m+2
        for l in range(m + 2, lmax + 1):
            k += l
            p[k] = z * f1[k] * p[k - l] - f2[k] * p[k - 2 * l + 1]
            p[k - 2 * l + 1] *= rescale

        p[k] *= rescale
        p[k - lmax] *= rescale

    # Final case P(lmax,lmax)
    rescale *= u
    kstart += lmax + 1

    p[kstart] = phase * pmm * sqr[2 * lmax] / sqr[2 * lmax - 1] * rescale

    return p
