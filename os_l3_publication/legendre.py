# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Module to handle Legendre polynomials."""

import numpy as np
from typing import Tuple
import numpy as np

#TODO read constants from file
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
        result[l, m, j] = P̄ₗᵐ(sin(latitude_j))
    """
    num_latitudes = len(sin_latitudes)
    result = np.zeros((max_degree + 1, max_degree + 1, num_latitudes), dtype=np.float64)

    for j, sin_phi in enumerate(sin_latitudes):
        plm_vector = compute_plmbar(lmax=max_degree, z=sin_phi, csphase=csphase, cnorm=cnorm)
        for l in range(max_degree + 1):
            for m in range(l + 1):
                index = l * (l + 1) // 2 + m
                result[l, m, j] = plm_vector[index]

    return result

def compute_plmbar(lmax: int, z: float, csphase: int = CS_PHASE_DEFAULT, cnorm: int = 0) -> np.ndarray:
    """
    Compute fully normalized associated Legendre functions (PlmBar) up to degree lmax.

    Parameters
    ----------
    lmax : int
        Maximum degree of spherical harmonics.
    z : float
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
        Indexing is such that index(l, m) = l*(l+1)//2 + m.
    """
    if not (-1.0 <= z <= 1.0):
        raise ValueError("z must be in [-1, 1]")

    size = (lmax + 1) * (lmax + 2) // 2
    p = np.zeros(size, dtype=np.float64)

    # Precompute square roots
    sqr = np.sqrt(np.arange(1, 2 * lmax + 2, dtype=np.float64))  # 1-based indexing

    # Coefficients for recursion
    f1 = np.zeros(size, dtype=np.float64)
    f2 = np.zeros(size, dtype=np.float64)

    k = 3
    for l in range(2, lmax + 1):
        k += 1
        f1[k] = sqr[2*l - 2] * sqr[2*l] / l
        f2[k] = (l - 1) * sqr[2*l] / (sqr[2*l - 4] * l)
        for m in range(1, l - 1):
            k += 1
            f1[k] = sqr[2*l] * sqr[2*l - 2] / (sqr[l + m - 1] * sqr[l - m - 1])
            f2[k] = (
                sqr[2*l] * sqr[l - m - 2] * sqr[l + m - 2]
                / (sqr[2*l - 4] * sqr[l + m - 1] * sqr[l - m - 1])
            )
        k += 2

    # sin(theta) from cos(theta) = z
    u = np.sqrt(1.0 - z*z)

    def idx(l, m):
        return l * (l + 1) // 2 + m

    # P_0^0
    p[idx(0, 0)] = 1.0
    if lmax == 0:
        return p

    # P_1^0
    p[idx(1, 0)] = np.sqrt(3.0) * z

    for l in range(2, lmax + 1):
        k = idx(l, 0)
        p[k] = f1[k] * z * p[idx(l - 1, 0)] - f2[k] * p[idx(l - 2, 0)]

    # Initial phase and rescaling
    phase = float(csphase)
    pmm = (np.sqrt(2.0) if cnorm == 0 else 1.0) * SCALE_FACTOR
    rescalem = 1.0 / SCALE_FACTOR
    kstart = 0

    for m in range(1, lmax):
        rescalem *= u
        kstart = kstart + m + 1

        # P_m^m
        pmm *= phase * np.sqrt(2 * m + 1) / np.sqrt(2 * m)
        p[kstart] = pmm

        # P_{m+1}^m
        p[idx(m + 1, m)] = z * np.sqrt(2 * m + 3) * pmm

        # P_l^m for l > m+1
        for l in range(m + 2, lmax + 1):
            k = idx(l, m)
            p[k] = z * f1[k] * p[idx(l - 1, m)] - f2[k] * p[idx(l - 2, m)]
            p[idx(l - 2, m)] *= rescalem
        # Rescale
        p[idx(lmax, m)] *= rescalem
        p[idx(lmax - 1, m)] *= rescalem

    # Final m = lmax term: P_lmax^lmax
    rescalem *= u
    kstart = kstart + m + 1
    p[kstart] = phase * pmm * np.sqrt(2 * lmax + 1) / np.sqrt(2 * lmax) * rescalem

    return p


def get_max_kff_records(max_degree: int) -> int:
    """
    Compute the number of coefficient records required for
    storing fully normalized associated Legendre functions.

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


#TODO: for testing only, remove before merge!!!
if __name__ == "__main__":
    max_degree = 5
    latitudes_deg = np.linspace(-90, 90, 3)
    sin_latitudes = np.sin(np.radians(latitudes_deg))

    PNM = compute_legendre_polynomials(max_degree, sin_latitudes)

    print("PNM[2,1,:] =", PNM[2, 1, :])  # Associated Legendre P_2^1 for each latitude

    print(f"max_degree = {96}, required_records = {get_max_kff_records(96)}")
