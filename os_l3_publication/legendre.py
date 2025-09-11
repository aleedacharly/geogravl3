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
        (lmax+1, lmax+1, lat_rows), where result[l, m, j] = P̄_l^m(sin_lat[j]).
    """
    polynomials = np.zeros((lmax + 1, lmax + 1, lat_rows), dtype=np.float64)

    for j in range(1, lat_rows + 1):
        sinj = float(sin_lat[j - 1])
        pp = legendre_normalized(lmax, sinj)
        for l in range(0, lmax + 1):
            for m in range(0, l + 1):
                index_plm = l * (l + 1) // 2 + m
                polynomials[l, m, j - 1] = pp[index_plm]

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

    phase = 1.0
    scalef = 1.0e-280


    # Precompute square roots of integers that are used several times.
    sqr = [math.sqrt(float(l)) for l in range(1, 2 * lmax + 2)]

    # Precompute multiplicative factors used in recursion relationships
 	#	Plmbar(l,m) = x*f1(l,m)*Plmbar(l-1,m) - Plmbar(l-2,m)*f2(l,m)
	#	k = l*(l+1)/2 + m + 1
    #	Note that prefactors are not used for the case when m=l and m=l-1,
    #	as a different recursion is used for these two values.

    k = 3
    f1 = np.empty((lmax + 1) * (lmax + 2) // 2, dtype=np.float64)
    f2 = np.empty((lmax + 1) * (lmax + 2) // 2, dtype=np.float64)
    #for l in range(2, lmax + 1):
    for l in range(2, lmax + 1):
        k += 1
        f1[k - 1] = sqr[2 * l - 2] * sqr[2 * l] / float(l)
        f2[k - 1] = float(l - 1) * sqr[2 * l] / sqr[2 * l - 4] / float(l)
        for m in range(1, l - 1):
            k += 1
            f1[k - 1] = sqr[2 * l] * sqr[2 * l - 2] / sqr[l + m - 1] / sqr[l - m - 1]
            f2[k - 1] = sqr[2 * l] * sqr[l - m - 2] * sqr[l + m - 2] / sqr[2 * l - 4] / sqr[l + m - 1] / sqr[l - m - 1]
        k += 2

    # Calculate P(l,0). These are not scaled.
    u = math.sqrt((1.0 - z) * (1.0 + z))
    p = np.empty((lmax + 1) * (lmax + 2) // 2, dtype=np.float64)
    p[:] = np.nan

    p[0] = 1.0
    p[1] = sqr[2] * z

    k = 1

   # for l in range(2, lmax + 1):
    for l in range(2, 6):
        k = k + l
        p[k] = f1[k] * z * p[k - l] - f2[k] * p[k - 2 * l + 1]

    # Calculate P(m, m), P(m + 1, m), and P(l, m)
    pmm = sqr[1] * scalef
    rescalem = 1.0e0 / scalef

    kstart = 0  # Fortran startete bei 1

   # for m in range(1, lmax-1):  # do m = 1, lmax - 1
    for m in range(1, 4):
        rescalem *= u
        # Calculate P(m,m)
        kstart = kstart + m + 1
        pmm = phase * pmm * sqr[2*m] / sqr[2*m-1]
        p[kstart] = pmm
        print(kstart)
        # Calculate P(m+1,m)
        k = kstart + m + 1
        p[k] = z * sqr[2 * m + 2] * pmm
        print(k)

        # Calculate P(l,m)
       # for l in range(m + 2, lmax + 1):
        for l in range(m + 2, 6):
            k = k + l
            p[k] = z * f1[k] * p[k - l] - f2[k] * p[k - 2 * l + 1]
            print(k)
            p[k - 2 * l + 1] *= rescalem
            print(k - 2 * l + 1)
        print("---------")

        p[k] *= rescalem
        p[k - lmax] *= rescalem

    #print(np.count_nonzero(np.isnan(p)))


    # Calculate P(lmax,lmax)
    rescalem *= u
    kstart = kstart + lmax + 1
#    p[kstart] = phase * pmm * sqr[2 * lmax + 1] / sqr[2 * lmax] * rescalem

    #print(np.count_nonzero(np.isnan(p)))

    # TODO remove the nan check
    return p
