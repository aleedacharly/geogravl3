# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Module to handle Legendre polynomials."""

import numpy as np
from math import factorial, sqrt

# TODO read constants from file
SCALE_FACTOR = 1e-280  # matches Fortran's scalef
CS_PHASE_DEFAULT = 1   # default: do NOT include (-1)^m


def compute_legendre_polynomials(
    max_degree: int,
    sin_latitudes: np.ndarray,
    csphase: int = 1,
    cnorm: int = 0
) -> np.ndarray:
    """
    Compute fully normalized associated Legendre functions (PlmBar) for multiple latitudes.

    Parameters
    ----------
    max_degree : int
        Maximum degree of spherical harmonics.
    sin_latitudes : np.ndarray
        1D array of sin(latitude) values.
    csphase : int, optional
        Whether to apply the Condon–Shortley phase factor (-1)^m.
        Use 1 to exclude (default), -1 to include.
    cnorm : int, optional
        0: real normalization (default), 1: complex normalization.

    Returns
    -------
    np.ndarray
        3D array of shape (max_degree+1, max_degree+1, num_latitudes) where
        result[degree, m, j] = P̄ₗᵐ(sin(latitude_j))
    """
    num_latitudes = len(sin_latitudes)
    result = np.zeros((max_degree + 1, max_degree + 1, num_latitudes), dtype=np.float64)

    for j, sin_phi in enumerate(sin_latitudes):
        plm_vector = compute_plmbar(lmax=max_degree, sin_latitude=sin_phi, csphase=csphase, cnorm=cnorm)
        for degree in range(max_degree + 1):
            for m in range(degree + 1):
                index = degree * (degree + 1) // 2 + m
                result[degree, m, j] = plm_vector[index]

    return result


def compute_plmbar(lmax: int, sin_lat: float) -> np.ndarray:
    """
    Computes fully normalized associated Legendre functions P̅_l^m(sin_lat)
    for degrees l = 0..lmax and orders m = 0..l.

    Args:
        lmax (int): Maximum degree l.
        sin_lat (float): sin(latitude), where latitude is in radians.

    Returns:
        np.ndarray: Flattened array of size (lmax+1)*(lmax+2)//2
                    containing fully normalized associated Legendre functions.
    """
    cos_lat = sqrt(1.0 - sin_lat**2)
    num_elements = (lmax + 1) * (lmax + 2) // 2
    plm = np.zeros(num_elements, dtype=np.float64)

    def idx(l, m):
        return l * (l + 1) // 2 + m

    plm[idx(0, 0)] = 1.0  # P̅_0^0

    if lmax == 0:
        return plm

    for l in range(1, lmax + 1):
        for m in range(0, l + 1):
            norm_factor = sqrt((2 - (m == 0)) * (2 * l + 1) * factorial(l - m) / factorial(l + m))

            if l == m:
                # Diagonal term
                plm[idx(l, m)] = norm_factor * (2 * m - 1) * cos_lat * plm[idx(m - 1, m - 1)]
            elif l == 1 and m == 0:
                plm[idx(l, m)] = norm_factor * sin_lat * plm[idx(0, 0)]
            else:
                a = sqrt((4 * l**2 - 1) / (l**2 - m**2))
                b = sqrt(((l - 1)**2 - m**2) / (4 * (l - 1)**2 - 1)) if l > 1 else 0
                plm[idx(l, m)] = norm_factor * (
                    a * sin_lat * plm[idx(l - 1, m)] - b * plm[idx(l - 2, m)]
                )

    return plm


def get_max_kff_records(max_degree: int) -> int:
    """
    Compute the number of coefficient records required for storing fully normalized associated Legendre functions.

    Parameters
    ----------
    max_degree : int
        Maximum spherical harmonic degree.

    Returns
    -------
    int
        Number of records required, equal to (max_degree + 1)*(max_degree + 2) // 2
    """
    if max_degree < 0:
        raise ValueError("max_degree must be >= 0")
    return (max_degree + 1) * (max_degree + 2) // 2
