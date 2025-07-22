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


def compute_plmbar(lmax: int, sin_latitude: float, csphase: int = CS_PHASE_DEFAULT, cnorm: int = 0) -> np.ndarray:
    """
    Compute fully normalized associated Legendre functions (PlmBar) up to degree lmax.

    Parameters
    ----------
    lmax : int
        Maximum degree of spherical harmonics.
    sin_latitude : float
        Input value, z = cos(colatitude) = sin(latitude).
    csphase : int, optional
        Whether to include the Condon–Shortley phase (-1)^order.
        Use 1 to exclude (default), -1 to include.
    cnorm : int, optional
        If 0, use real normalization (default). If 1, complex normalization.

    Returns
    -------
    np.ndarray
        A 1D array of size (lmax+1)*(lmax+2)//2 with normalized associated Legendre functions.
        Indexing is such that index(degree, order) = degree*(degree+1)//2 + order.
    """
    if not (-1.0 <= sin_latitude <= 1.0):
        raise ValueError("z must be in [-1, 1]")

    size = (lmax + 1) * (lmax + 2) // 2
    plm_values = np.zeros(size, dtype=np.float64)

    # Precompute square roots
    sqr = np.sqrt(np.arange(1, 2 * lmax + 2, dtype=np.float64))  # 1-based indexing

    # Coefficients for recursion
    f1 = np.zeros(size, dtype=np.float64)
    f2 = np.zeros(size, dtype=np.float64)

    k = 3
    for degree in range(2, lmax + 1):
        k += 1
        f1[k] = sqr[2*degree - 2] * sqr[2*degree] / degree
        f2[k] = (degree - 1) * sqr[2*degree] / (sqr[2*degree - 4] * degree)
        for order in range(1, degree - 1):
            k += 1
            f1[k] = sqr[2*degree] * sqr[2*degree - 2] / (sqr[degree + order - 1] * sqr[degree - order - 1])
            f2[k] = (
                sqr[2*degree] * sqr[degree - order - 2] * sqr[degree + order - 2]
                / (sqr[2*degree - 4] * sqr[degree + order - 1] * sqr[degree - order - 1])
            )
        k += 2

    # sin(theta) from cos(theta) = z
    u = np.sqrt(1.0 - sin_latitude * sin_latitude)

    def idx(degree, order):
        return degree * (degree + 1) // 2 + order

    # P_0^0
    plm_values[idx(0, 0)] = 1.0
    if lmax == 0:
        return plm_values

    # P_1^0
    plm_values[idx(1, 0)] = np.sqrt(3.0) * sin_latitude

    for degree in range(2, lmax + 1):
        k = idx(degree, 0)
        plm_values[k] = f1[k] * sin_latitude * plm_values[idx(degree - 1, 0)] - f2[k] * plm_values[idx(degree - 2, 0)]

    # Initial phase and rescaling
    phase = float(csphase)
    pmm = (np.sqrt(2.0) if cnorm == 0 else 1.0) * SCALE_FACTOR
    rescalem = 1.0 / SCALE_FACTOR
    kstart = 0

    order = 1
    for order in range(1, lmax):
        rescalem *= u
        kstart = kstart + order + 1

        # P_m^order
        pmm *= phase * np.sqrt(2 * order + 1) / np.sqrt(2 * order)
        plm_values[kstart] = pmm

        # P_{order+1}^order
        plm_values[idx(order + 1, order)] = sin_latitude * np.sqrt(2 * order + 3) * pmm

        # P_l^order for degree > order+1
        for degree in range(order + 2, lmax + 1):
            k = idx(degree, order)
            plm_values[k] = (sin_latitude * f1[k] * plm_values[idx(degree - 1, order)] -
                             f2[k] * plm_values[idx(degree - 2, order)])
            plm_values[idx(degree - 2, order)] *= rescalem
        # Rescale
        plm_values[idx(lmax, order)] *= rescalem
        plm_values[idx(lmax - 1, order)] *= rescalem

    # Final order = lmax term: P_lmax^lmax
    rescalem *= u
    kstart = kstart + order + 1
    plm_values[kstart] = phase * pmm * np.sqrt(2 * lmax + 1) / np.sqrt(2 * lmax) * rescalem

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


# TODO: for testing only, remove before merge!!!
if __name__ == "__main__":
    max_degree = 5
    latitudes_deg = np.linspace(-90, 90, 3)
    sin_latitudes = np.sin(np.radians(latitudes_deg))

    PNM = compute_legendre_polynomials(max_degree, sin_latitudes)

    print("PNM[2,1,:] =", PNM[2, 1, :])  # Associated Legendre P_2^1 for each latitude

    print(f"max_degree = {96}, required_records = {get_max_kff_records(96)}")
