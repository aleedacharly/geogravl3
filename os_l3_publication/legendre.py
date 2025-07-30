# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Module to handle Legendre polynomials."""

import numpy as np

# TODO read constants from file
SCALE_FACTOR = 1e-280  # matches Fortran's scalef
CS_PHASE_DEFAULT = 1   # default: do NOT include (-1)^m


def legnorm(degrees: np.ndarray, order: np.ndarray, colat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    LEGNORM: Computes normalized associated Legendre polynomials and their derivatives.

    IN:
        - degrees     : Array of degrees of polynomials.
        - m     : Order of polynomials.
        - colat : Vector of colatitudes in degrees.

    OUT:
        - p : Array of normalised associated Legendre polynomials
        - dp: Array of the derivatives of the normalised associated Legendre polynomials

    USAGE EXAMPLE:
        p, dp = legnorm(l, m, col)

    HISTORY:
        - 31/10/2011, Michael Murboeck, Muenchen
        - 11/07/2024, Linus Shihora, GFZ, Potsdam
            porting to python
    TODO:
        - Does not work for len(l) < 3
        - Make sure that single l inputs are possible
        - Input must be numpy array. Make sure it works for lists too
    """
    if order < 0:
        raise ValueError('Order m must be > 0.')

    if degrees.ndim != 1:
        raise ValueError('Array of degrees l must be of dimension 1.')

    if not np.all(degrees.astype(int) == degrees):
        raise TypeError('Array of degrees l must contain only integers.')

    if not np.any(degrees >= order):
        raise ValueError('All degrees l must be larger than the order m.')

    colat = np.asarray(colat) * np.pi / 180
    if colat.ndim == 1:
        colat = colat[:, np.newaxis]

    lmax = np.max(degrees)
    t = np.cos(colat)
    y = np.sqrt(1 - t ** 2)
    p00 = np.ones(t.shape)
    dp00 = np.zeros(t.shape)
    p = np.zeros((len(t), lmax - order + 1))
    dp = np.zeros((len(t), lmax - order + 1))

    if order == 0:
        plm3 = np.sqrt(3) * t  # P10
        plm2 = np.sqrt(5) * (3 * t ** 2 - 1) / 2  # P20
        p[:, :3] = np.hstack([p00, plm3, plm2])
        dplm3 = -y * wlmfun(1, 0)
        dplm2 = wlmfun(2, 0) * (-y * plm3 + t * dplm3)
        dp[:, :3] = np.hstack([dp00, dplm3, dplm2])
    elif order == 1:
        plm3 = np.sqrt(3) * y  # P11
        plm2 = np.sqrt(15) * t * y  # P21
        p[:, :2] = np.hstack([plm3, plm2])
        dplm3 = wlmfun(1, 1) * t
        dplm2 = wlmfun(2, 1) * (-y * plm3 + t * dplm3)
        dp[:, :2] = np.hstack([dplm3, dplm2])
    else:
        plm3 = np.zeros(t.shape)  # Pm-1,m
        plm2 = np.sqrt(15) * y ** 2 / 2  # P22
        dplm3 = np.zeros(t.shape)
        dplm2 = wlmfun(2, 2) * (np.sqrt(3) * t * y + wlmfun(1, 1) * y * t)
        for n in range(4, order + 1):
            dplm2 = wlmfun(n - 1, n - 1) * (t * plm2 + y * dplm2)
            plm2 = np.sqrt((2 * n - 1) / (2 * n - 2)) * y * plm2

        p[:, 0] = plm2[:, 0]
        dp[:, 0] = dplm2[:, 0]

    if lmax > max(2, order):
        for n in range(max(2, order) + 2, lmax + 2):
            plm1 = np.sqrt((2 * n - 1) / (n - order - 1) * (2 * n - 3) / (n + order - 1)) * t * plm2 - \
                   np.sqrt((2 * n - 1) / (2 * n - 5) * (n + order - 2) / (n + order - 1) * (n - order - 2) / (n - order - 1)) * plm3
            dplm1 = wlmfun(n - 1, order) * (-y * plm2 + t * dplm2 - dplm3 / wlmfun(n - 2, order))
            p[:, n - order - 1] = plm1[:, 0]
            dp[:, n - order - 1] = dplm1[:, 0]
            plm3, plm2 = plm2, plm1
            dplm3, dplm2 = dplm2, dplm1

    p = p[:, degrees - order]
    dp = dp[:, degrees - order]

    return p, dp


def wlmfun(degree: int, order: int) -> np.float64:
    """
    Compute normalizing coefficients for Legendre functions.

    This function calculates values based on relationships involving spherical
    harmonics weight functions. If `l` equals `m`, the function computes direct
    values determined by specific cases. Otherwise, it calculates a formula
    involving square roots based on both `l` and `m`.

    Parameters:
    l: int
        The first integer parameter used in the computation. Represents the degree
        of the spherical harmonics.
    m: int
        The second integer parameter used in the computation. Represents the order
        of the spherical harmonics.

    Returns:
    np.float64
        The computed value based on the relationship involving `l` and `m`.
    """
    if degree == order:
        if degree == 0:
            return 1
        elif degree == 1:
            return np.sqrt(3)
        else:
            return np.sqrt((2 * degree + 1) / (2 * degree))
    else:
        return np.sqrt((2 * degree + 1) / (degree + order) * (2 * degree - 1) / (degree - order))


def get_max_kff_rec(max_degree) -> int:
    """
    Calculate the maximum size of a coefficient record array based on the maximum degree.

    This function computes the maximum size of an array required to store coefficient
    records up to the given `max_degree`. Each element in the coefficient record is
    calculated by adding the current degree to the cumulative sum of the previous degree's
    coefficient. The maximum size is then derived by summing the elements and adding an
    offset.

    Parameters:
    max_degree: int
        Maximum degree for which the coefficient record is computed.

    Returns:
    int
        The maximum size of the coefficient record array.
    """
    coefficient_records = [0] * (max_degree + 1)
    coefficient_records[0] = 0

    for degree in range(1, max_degree + 1):
        coefficient_records[degree] = coefficient_records[degree - 1] + degree

    max_size = coefficient_records[max_degree] + max_degree + 1

    return max_size
