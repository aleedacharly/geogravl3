# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Module to handle Legendre polynomials."""

import numpy as np

# TODO read constants from file
SCALE_FACTOR = 1e-280  # matches Fortran's scalef
CS_PHASE_DEFAULT = 1   # default: do NOT include (-1)^m


def compute_legendre_polynomials(
    max_degree: int,
    sin_latitudes: np.ndarray,
    csphase: int = CS_PHASE_DEFAULT,
    cnorm: int = 0,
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
        Whether to include the Condon–Shortley phase (-1)^m.
        Use 1 to exclude (default), -1 to include.
    cnorm : int, optional
        If 0, use real normalization (default). If 1, complex normalization.

    Returns
    -------
    np.ndarray
        3D array of shape (max_degree+1, max_degree+1, num_latitudes) where
        result[degree, m, j] = P̄ₗᵐ(sin(latitude_j))
    """
    num_latitudes = len(sin_latitudes)
    result = np.zeros((max_degree + 1, max_degree + 1, num_latitudes), dtype=np.float64)

    for j, sin_phi in enumerate(sin_latitudes):
        plm_vector = compute_plmbar(max_degree=max_degree, sinlat=sin_phi, csphase=csphase, cnorm=cnorm)
        for degree in range(max_degree + 1):
            for m in range(degree + 1):
                index = degree * (degree + 1) // 2 + m
                result[degree, m, j] = plm_vector[index]

    return result


def compute_plmbar(max_degree: int, sinlat: float, csphase: int = CS_PHASE_DEFAULT, cnorm: int = 0) -> np.ndarray:
    """
    Compute fully normalized associated Legendre functions (PlmBar) up to degree lmax.

    Parameters
    ----------
    max_degree : int
        Maximum degree of spherical harmonics.
    sinlat : float
        Input value, z = cos(colatitude) = sin(latitude).
    csphase : int, optional
        Whether to include the Condon–Shortley phase (-1)^m.
        Use 1 to exclude (default), -1 to include.
    cnorm : int, optional
        If 0, use real normalization (default). If 1, complex normalization.

    Returns
    -------
    np.ndarray
        A 1D array of size (lmax+1)*(lmax+2)//2 with normalized associated Legendre functions.
        Indexing is such that index(degree, m) = degree*(degree+1)//2 + m.
    """
    if not (-1.0 <= sinlat <= 1.0):
        raise ValueError("z must be in [-1, 1]")

    size = (max_degree + 1) * (max_degree + 2) // 2
    plm_values = np.zeros(size, dtype=np.float64)

    # Precompute square roots
    sqr = np.sqrt(np.arange(1, 2 * max_degree + 2, dtype=np.float64))  # 1-based indexing

    # Coefficients for recursion
    f1 = np.zeros(size, dtype=np.float64)
    f2 = np.zeros(size, dtype=np.float64)

    k = 3
    for degree in range(2, max_degree + 1):
        k += 1
        f1[k] = sqr[2*degree - 2] * sqr[2*degree] / degree
        f2[k] = (degree - 1) * sqr[2*degree] / (sqr[2*degree - 4] * degree)
        for m in range(1, degree - 1):
            k += 1
            f1[k] = sqr[2*degree] * sqr[2*degree - 2] / (sqr[degree + m - 1] * sqr[degree - m - 1])
            f2[k] = (
                sqr[2*degree] * sqr[degree - m - 2] * sqr[degree + m - 2]
                / (sqr[2*degree - 4] * sqr[degree + m - 1] * sqr[degree - m - 1])
            )
        k += 2

    # sin(theta) from cos(theta) = z
    u = np.sqrt(1.0 - sinlat * sinlat)

    def idx(degree, order):
        return degree * (degree + 1) // 2 + order

    # P_0^0
    plm_values[idx(0, 0)] = 1.0
    if max_degree == 0:
        return plm_values

    # P_1^0
    plm_values[idx(1, 0)] = np.sqrt(3.0) * sinlat

    for degree in range(2, max_degree + 1):
        k = idx(degree, 0)
        plm_values[k] = f1[k] * sinlat * plm_values[idx(degree - 1, 0)] - f2[k] * plm_values[idx(degree - 2, 0)]

    # Initial phase and rescaling
    # Calculate P(m, m)
    phase = float(csphase)
    pmm = (np.sqrt(2.0) if cnorm == 0 else 1.0) * SCALE_FACTOR
    rescalem = 1.0 / SCALE_FACTOR
    kstart = 0

    for m in range(1, max_degree):
        rescalem *= u
        kstart = kstart + m + 1

        # P_m^m
        pmm *= phase * np.sqrt(2 * m + 1) / np.sqrt(2 * m)
        plm_values[kstart] = pmm

        # P_{m+1}^m
        plm_values[idx(m + 1, m)] = sinlat * np.sqrt(2 * m + 3) * pmm

        # P_l^m for degree > m+1
        for degree in range(m + 2, max_degree + 1):
            k = idx(degree, m)
            plm_values[k] = sinlat * f1[k] * plm_values[idx(degree - 1, m)] - f2[k] * plm_values[idx(degree - 2, m)]
            plm_values[idx(degree - 2, m)] *= rescalem
        # Rescale
        plm_values[idx(max_degree, m)] *= rescalem
        plm_values[idx(max_degree - 1, m)] *= rescalem

    # Final m = lmax term: P_lmax^lmax
    rescalem *= u
    kstart = kstart + m + 1
    plm_values[kstart] = phase * pmm * np.sqrt(2 * max_degree + 1) / np.sqrt(2 * max_degree) * rescalem

    return plm_values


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
