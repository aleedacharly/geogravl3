# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Module to handle degree one terms."""


from logging import Logger
from typing import Tuple

import numpy as np

from ..spherical_harmonics.legendre import legendre
from ...datamodels.grids import Grid2DObject
from ...datamodels.shc import SHObject
from ...processing.spherical_harmonics.sh_synthesis import sh_synthesis
from ...utils.utils import get_constant, land_ocean_mask_buffer


def estimate_degree1_sh(
    logger: Logger,
    cs_mat: SHObject,
    lomask: Grid2DObject,
    lmax: int,
    love_numbers: dict[str, float],
    n_it: int = 5,
    buf: int = 200
) -> np.ndarray:
    """
    Estimates degree-1 spherical harmonics expansion for solid Earth geophysics applications.

    This function computes the degree-1 spherical harmonics expansion coefficients
    using the input spherical harmonic coefficients, love number information, and
    land-ocean mask data. It performs several matrix operations and iterative computations
    to arrive at the degree-1 coefficients. The output coefficients are used to model the
    Earth's water mass distribution and related geophysical parameters.

    Parameters:
        logger (Logger): A logging object used to record computation progress and debug information.
        cs_mat (SHObject): Input spherical harmonic coefficient matrix containing both
            cosine (C) and sine (S) terms for expansion up to a certain degree.
        lomask (Grid2DObject): A 2D grid object representing the land-ocean mask data.
        lmax (int): The maximum spherical harmonic degree included in the calculation.
        love_numbers (dict[str, float]): Dictionary containing Love numbers (e.g., 'k')
            instrumental in scaling spherical harmonic coefficients.
        n_it (int): Number of iterations for sequential refinement during computation
            Defaults to 5.
        buf (int): Buffer size used for calculating the land-ocean mask. Defaults to 200.

    Returns:
        np.ndarray: A NumPy array containing the refined degree-1 coefficients after
            all iterations. The coefficients are returned in terms of equivalent
            water height (EWH).
    """
    # constants:
    radius = get_constant("earths_radius_iers")
    density = get_constant("earths_density")

    # ensure square sub-matrices up to lmax
    cnm = cs_mat.cnm[: lmax + 1, : lmax + 1]
    snm = cs_mat.snm[: lmax + 1, : lmax + 1]

    # Build the combined C/S coefficient matrix (l2b_cs)
    l2b_cs = np.zeros((lmax + 1, lmax + 1), dtype=float)
    for degree in range(lmax + 1):
        for m in range(degree + 1):
            l2b_cs[degree, m] = cnm[degree, m]
            if m != 0:
                l2b_cs[m - 1, degree] = snm[degree, m]

    # Convert to the concatenated [S... | C...] layout ("cs2") exactly like MATLAB:
    c_tmp = np.tril(l2b_cs)                    # lower triangle (C)
    s_tmp = np.triu(l2b_cs, 1).T               # (triu(...,1))' in MATLAB
    s_part = s_tmp[:, (s_tmp.shape[1] - 2)::-1]  # columns end-1 down to 1 (0-based)
    l2b_cs2 = np.concatenate([s_part, c_tmp], axis=1)  # shape: (lmax+1, 2*lmax+1)

    k_lovenumber = np.asarray(love_numbers["k"])
    l_arr = np.arange(lmax + 1)
    f_ewh = (radius * density / 3.0) * (2 * l_arr + 1) / (1.0 + k_lovenumber[: lmax + 1])

    # Apply diag(f_ewh)
    l2b_cs2_ewh = (f_ewh[:, None]) * l2b_cs2

    FourPiRR = 4.0 * np.pi * radius * radius

    # Ocean mask selection and prep

    ocean_mask = land_ocean_mask_buffer(logger=logger, lo_mask=lomask, buffer=buf)

    # Build oc_mask_cs2 like for l2b_cs2
    c_tmp = np.tril(ocean_mask)
    s_tmp = np.triu(ocean_mask, 1).T
    s_part = s_tmp[:, (s_tmp.shape[1] - 2)::-1]
    oc_mask_cs2 = np.concatenate([s_part, c_tmp], axis=1)  # (lmax+1, 2*lmax+1)

    # Ocean area

    oc_area = float(int_sphere(logger=logger, lon=ocean_mask.lon, lat=ocean_mask.lat, func=oc_mask_cs2, radius=radius))

    # Call synthesis (returns Grid3DObject)
    shc_list = [cs_mat]
    grid_obj = sh_synthesis(
        shc=shc_list,
        gridinfo=ocean_mask.get_grid_info_dict(),
        love_numbers=love_numbers,
        n_max=lmax,
        ref_surface="spherical",
    )

    l2b_grid = getattr(grid_obj, "grid")
    l2b_grid_ewh = l2b_grid[0] if l2b_grid.ndim == 3 else l2b_grid

    # Iterations
    cs1_ewh_eust = np.zeros((3, n_it), dtype=float)
    cs1_eust = np.zeros((3, n_it), dtype=float)

    for it in range(n_it):
        temp = l2b_cs2_ewh.copy()
        if it > 0:
            prev = cs1_ewh_eust[:, it - 1]
            s11, c10, c11 = prev[2], prev[0], prev[1]
            temp[1, [lmax - 1, lmax, lmax + 1]] = [s11, c10, c11]

        oc_mass = FourPiRR * float(np.sum(temp * oc_mask_cs2))

        row = 1  # 0-based for MATLAB row 2
        c10_val = oc_mask_cs2[row, lmax] * oc_mass / oc_area          # lmax+1 -> index lmax
        c11_val = oc_mask_cs2[row, lmax + 1] * oc_mass / oc_area      # lmax+2 -> index lmax+1
        s11_val = oc_mask_cs2[row, lmax - 1] * oc_mass / oc_area      # lmax   -> index lmax-1
        cs1_oc_eust_row = np.array([c10_val, c11_val, s11_val], dtype=float)

        d1 = degree_one_sw06(logger=logger, grid_obj=ocean_mask, kappa=l2b_grid_ewh, oc_n1=cs1_oc_eust_row)
        d1 = np.asarray(d1, dtype=float).reshape(3)

        cs1_ewh_eust[:, it] = d1

        cs1_eust[:, it] = cs1_ewh_eust[:, it] / f_ewh[1]

    return cs1_eust


def int_sphere(logger: Logger, lon: np.ndarray, lat: np.ndarray, func: np.ndarray, radius: float) -> float:
    """
    Numerical integration on a sphere over a regular lon/lat grid.

    Parameters
    ----------
    logger: Logger
        Logger object
    lon : (nlon,) array_like
        Longitudes in degrees. Must be equally spaced.
    lat : (nlat,) array_like
        Latitudes in degrees. Must be equally spaced.
    func : (nlat, nlon) array_like
        Field values on the (lat x lon) grid.
    radius : float
        Sphere radius (same units as desired for area, e.g. meters or 1 for unit sphere).

    Returns
    -------
    float
        Integral over the sphere of `func`.
    """
    if lon is None or lat is None or func is None or radius is None:
        raise ValueError("int_sphere: wrong number of arguments!")

    lon = np.asarray(lon).reshape(-1)  # 1D
    lat = np.asarray(lat).reshape(-1)  # 1D
    func = np.asarray(func, dtype=float)

    nlat = lat.size
    nlon = lon.size

    if func.shape != (nlat, nlon):
        raise ValueError("int_sphere: Func must be of size lat x lon!")

    # equally spaced checks (tolerant to tiny float noise)
    def _equally_spaced(x: np.ndarray) -> bool:
        if x.size < 2:
            return True
        d = np.diff(x)
        return np.allclose(d, d[0], rtol=0, atol=max(1e-12, 1e-9 * max(1.0, float(np.abs(d[0])))))

    message = "int_sphere: latitude vector must be equally spaced!"
    if not _equally_spaced(lat):
        logger.error(message)
        raise ValueError(message)
    if not _equally_spaced(lon):
        logger.error(message)
        raise ValueError(message)

    # set NaNs to zero (MATLAB: func(isnan)=0)
    func = np.nan_to_num(func, copy=False)

    # grid resolution (degrees)
    dlon = (lon.max() - lon.min()) / (nlon - 1) if nlon > 1 else 0.0
    dlat = (lat.max() - lat.min()) / (nlat - 1) if nlat > 1 else 0.0

    # handle global grid wrap (0..360 or -180..180) -> drop first column to avoid duplicate meridian
    int_cap = 0.0
    if nlon >= 2 and np.isclose(abs(lon[0] - lon[-1]), 360.0):
        func = func[:, 1:]
        lon = lon[1:]
        nlon = lon.size

    # polar cap handling (gridline registration: pole exactly present)
    if nlat >= 1 and (np.isclose(abs(lat[0]), 90.0) or np.isclose(abs(lat[-1]), 90.0)):
        # warn if pole row values differ
        if np.isclose(abs(lat[0]), 90.0) and not np.allclose(func[0, :], func[0, 0]):
            logger.warning(
                "int_sphere: Grid seems to include the pole, but the grid values at the pole differ!",
                RuntimeWarning,
            )
        if np.isclose(abs(lat[-1]), 90.0) and not np.allclose(func[-1, :], func[-1, 0]):
            logger.warning(
                "int_sphere: Grid seems to include the pole, but the grid values at the pole differ!",
                RuntimeWarning,
            )

        # spherical cap area using cap height for half-lat spacing
        h = radius * (1.0 - np.cos(np.deg2rad(dlat / 2.0)))
        area_cap = 2.0 * np.pi * radius * h  # 2πR h

        if np.isclose(abs(lat[0]), 90.0):
            int_cap += func[0, 0] * area_cap
            func = func[1:, :]
            lat = lat[1:]
            nlat = lat.size

        if nlat > 0 and np.isclose(abs(lat[-1]), 90.0):
            int_cap += func[-1, 0] * area_cap
            func = func[:-1, :]
            lat = lat[:-1]
            nlat = lat.size

    # area per grid cell (depends only on latitude), matching MATLAB expression:
    # area = R^2 * (dlon*pi/180) * 2 * cosd(lat) * sind(dlat/2)
    if nlat == 0 or nlon == 0:
        # nothing left but possibly caps
        return float(int_cap)

    cos_lat = np.cos(np.deg2rad(lat))                    # (nlat,)
    sin_dlat2 = np.sin(np.deg2rad(dlat / 2.0))           # scalar
    area_row = (radius ** 2) * (dlon * np.pi / 180.0) * 2.0 * cos_lat * sin_dlat2  # (nlat,)
    area = np.repeat(area_row[:, None], nlon, axis=1)    # (nlat, nlon)

    integral = np.sum(func * area) + int_cap
    return float(integral)


def degree_one_sw06(logger: Logger, grid_obj: Grid2DObject, kappa: np.ndarray, oc_n1: np.ndarray) \
        -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Swenson & Wahr (2006) degree-1 solution using a grid and an ocean mask.

    Parameters
    ----------
    logger : Logger
    grid_obj : Grid2DObject
        Must provide attributes:
          - grid : (nlat, nlon) array-like, ocean mask (0/1 or weights)
          - lat  : (nlat,) latitudes in degrees, equally spaced
          - lon  : (nlon,) longitudes in degrees, equally spaced
    kappa : (nlat, nlon) array_like
        Surface mass change field [kg/m^2]. (Degree-1 must be excluded in its synthesis.)
    oc_n1 : (3,) or (3,1) array_like
        Degree-1 surface mass coefficients of the ocean [kg/m^2], ordered
        [g_deg1_order0_cos, g_deg1_order1_cos, g_deg1_order1_sin].

    Returns
    -------
    degree1_coefficients : (3,) ndarray
        Estimated degree-1 surface mass coefficients [kg/m^2] (g_deg1_order0_cos, g_deg1_order1_cos, g_deg1_order1_sin).
    g_vector : (3,) ndarray
        g_vector vector (g_deg1_order0_cos, g_deg1_order1_cos, g_deg1_order1_sin).
    influence_matrix : (3,3) ndarray
        influence_matrix matrix.
    """
    oc_mask = grid_obj.grid
    lat = grid_obj.lat
    lon = grid_obj.lon

    nlat, nlon = oc_mask.shape
    if kappa.shape != (nlat, nlon):
        message = "degree_one_sw06: kappa must match oc_mask (lat x lon)."
        logger.error(message)
        raise ValueError(message)

    oc_n1 = np.asarray(oc_n1, dtype=float).reshape(-1)
    if oc_n1.size != 3:
        message = "degree_one_sw06: oc_n1 must be length 3 (g_deg1_order0_cos, g_deg1_order1_cos, g_deg1_order1_sin)."
        logger.error(message)
        raise ValueError(message)

    # --- Legendre functions (fully normalized) for l=1
    # Your legendre() expects sin(latitude) values:
    sin_lat = np.sin(np.deg2rad(lat))                 # shape (nlat,)
    polynomials = legendre(lmax=1, lat_rows=nlat, sin_lat=sin_lat)   # shape (2,2,nlat)
    # Extract degree-1, m=0 and m=1 rows over latitude:
    p_deg1_order0_lat = polynomials[1, 0, :]   # shape (nlat,)
    p_deg1_order1_lat = polynomials[1, 1, :]   # shape (nlat,)

    # Expand to (nlat, nlon) for grid operations
    p_deg1_order0 = p_deg1_order0_lat[:, None] * np.ones((1, nlon))
    p_deg1_order1 = p_deg1_order1_lat[:, None] * np.ones((1, nlon))

    # cos(m*lambda), sin(m*lambda) for m=1, expanded to (nlat, nlon)
    cos_ml_row = np.cos(np.deg2rad(lon))               # (nlon,)
    sin_ml_row = np.sin(np.deg2rad(lon))               # (nlon,)
    cos_ml = np.broadcast_to(cos_ml_row, (nlat, nlon))  # (nlat, nlon)
    sin_ml = np.broadcast_to(sin_ml_row, (nlat, nlon))  # (nlat, nlon)

    # --- Build fields and integrate (unit sphere radius=1 — matches your MATLAB usage)
    # g_vector vector
    func = p_deg1_order0 * oc_mask * kappa
    g_deg1_order0_cos = (1.0 / (4.0 * np.pi)) * int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0)

    func = p_deg1_order1 * cos_ml * oc_mask * kappa
    g_deg1_order1_cos = (1.0 / (4.0 * np.pi)) * int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0)

    func = p_deg1_order1 * sin_ml * oc_mask * kappa
    g_deg1_order1_sin = (1.0 / (4.0 * np.pi)) * int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0)

    g_vector = np.array([g_deg1_order0_cos, g_deg1_order1_cos, g_deg1_order1_sin], dtype=float)

    # influence_matrix matrix
    func = p_deg1_order0 * oc_mask * p_deg1_order0
    i_deg1_order0_cos__deg1_order0_cos = ((1.0 / (4.0 * np.pi)) *
                                          int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0))

    func = p_deg1_order0 * oc_mask * p_deg1_order1 * cos_ml
    i_deg1_order0_cos__deg1_order1_cos = ((1.0 / (4.0 * np.pi)) *
                                          int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0))
    i_deg1_order1_cos__deg1_order0_cos = i_deg1_order0_cos__deg1_order1_cos

    func = p_deg1_order0 * oc_mask * p_deg1_order1 * sin_ml
    i_deg1_order0_cos__deg1_order1_sin = ((1.0 / (4.0 * np.pi)) *
                                          int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0))
    i_deg1_order1_sin__deg1_order0_cos = i_deg1_order0_cos__deg1_order1_sin

    func = p_deg1_order1 * cos_ml * oc_mask * p_deg1_order1 * cos_ml
    i_deg1_order1_cos__deg1_order1_cos = ((1.0 / (4.0 * np.pi)) *
                                          int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0))

    func = p_deg1_order1 * cos_ml * oc_mask * p_deg1_order1 * sin_ml
    i_deg1_order1_cos__deg1_order1_sin = ((1.0 / (4.0 * np.pi)) *
                                          int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0))
    i_deg1_order1_sin__deg1_order1_cos = i_deg1_order1_cos__deg1_order1_sin

    func = p_deg1_order1 * sin_ml * oc_mask * p_deg1_order1 * sin_ml
    i_deg1_order1_sin__deg1_order1_sin = ((1.0 / (4.0 * np.pi)) *
                                          int_sphere(logger=logger, lon=lon, lat=lat, func=func, radius=1.0))

    influence_matrix = np.array([
        [i_deg1_order0_cos__deg1_order0_cos, i_deg1_order0_cos__deg1_order1_cos, i_deg1_order0_cos__deg1_order1_sin],
        [i_deg1_order1_cos__deg1_order0_cos, i_deg1_order1_cos__deg1_order1_cos, i_deg1_order1_cos__deg1_order1_sin],
        [i_deg1_order1_sin__deg1_order0_cos, i_deg1_order1_sin__deg1_order1_cos, i_deg1_order1_sin__deg1_order1_sin],],
        dtype=float,
    )

    # --- Solve for degree-1 coefficients
    # degree1_coefficients = influence_matrix^{-1} * (oc_n1 - g_vector)
    rhs = oc_n1 - g_vector
    degree1_coefficients = np.linalg.solve(influence_matrix, rhs)

    return degree1_coefficients, g_vector, influence_matrix
