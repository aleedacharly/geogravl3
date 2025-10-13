# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Module to solve the sea level equation."""
import copy
import numpy as np
import datetime as dt

from os_l3_publication.datamodels.shc import SHObject
from os_l3_publication.datamodels.grids import Grid3DObject, Grid2DObject
from os_l3_publication.processing.spherical_harmonics.sh_analysis import sh_analysis
from os_l3_publication.processing.spherical_harmonics.sh_synthesis import sh_synthesis
from os_l3_publication.utils.utils import get_constant, ellipsoid_radius


def calc_sle(
        grid_ocean: Grid3DObject,
        *,
        n_iterations: int = 2,
        n_max: int = 180,
        love_numbers: dict,
        rotational_feedback: bool = True,
        only_ocean: bool = True,
        lo_mask: Grid2DObject) -> Grid3DObject:
    """
    Calculate Sea-Level Pattern for Surface Load on grid.

    Parameters
    ----------
    grid_ocean (Grid3DObject): grid storing the ocean mass
    n_iterations (int): Number of iterations, positive int, default=2
    n_max (int): maximum degree and order for SHA and SHS, positive int, default 180
    rotational_feedback (bool): Flag if rotational feedback should be considered, default True
    only_ocean (bool): Flag if output should be masked to ocean, default True
    lo_mask (Grid2DObject): land ocean mask

    Returns
    -------
    grid_sea_level_pattern_out (Grid3DObject): calculated sea level pattern

    """
    if n_iterations < 0:
        raise ValueError(f"Number of iterations has to be larger or equal to 0, n_iterations={n_iterations}")
    if n_max < 1:
        raise ValueError(f"Maximum degree has to be larger than 0, n_max={n_max}")

    # Reference ellipsoidal radius
    ellips_radius = ellipsoid_radius(45.0 * get_constant('deg_2_rad'))

    # Load love numbers
    # l_lovenumber = np.asarray(love_numbers["l"])
    k_lovenumber = np.asarray(love_numbers["k"])

    # --- Rotational feedback correction ---
    rotational_corr_cnm, rotational_corr_snm = _init_rotational_correction(
        rotational_feedback, n_max, k_lovenumber)

    # compute the area of the oceans
    ocean_area = global_weighted_sum(lo_mask, ellips_radius)

    # transform to shc for initial values
    initial_shc = sh_analysis(copy.deepcopy(grid_ocean), love_numbers=love_numbers, n_max=n_max)

    # loop over all time steps
    grid_sea_level_pattern_out = Grid3DObject(grid=np.zeros(grid_ocean.shape),
                                              dates=grid_ocean.dates,
                                              lon=grid_ocean.lon,
                                              lat=grid_ocean.lat)
    for t in range(grid_ocean.ntime-1):
        grid_ocean_t = grid_ocean.to_Grid2DObject(t)
        grid_sle_t = _compute_single_timestep(
            grid_ocean_t,
            lo_mask,
            ellips_radius,
            love_numbers,
            rotational_corr_cnm,
            rotational_corr_snm,
            n_max,
            n_iterations,
            ocean_area,
            initial_shc[t],
            only_ocean)

        grid_sea_level_pattern_out.grid[t, :, :] = grid_sle_t
    return grid_sea_level_pattern_out


def _compute_single_timestep(
        grid_ocean_timestep, lo_mask, ellips_radius, love_numbers,
        rotational_corr_cnm, rotational_corr_snm,
        n_max, n_iterations, ocean_area, initial_shc, only_ocean) -> np.ndarray:
    """Compute sea level pattern for one time step."""
    # Constants
    rho_water = get_constant('water_density')
    rho_earth = get_constant('earths_density')

    # Love numbers
    k_lovenumber = np.asarray(love_numbers["k"])
    h_lovenumber = np.asarray(love_numbers["h"])

    # Get grid infos of the input grid
    grid_info = grid_ocean_timestep.get_grid_info_dict()

    # sum over the loading of the current months
    sum_load = global_weighted_sum(grid_ocean_timestep, ellips_radius)
    # initialising all grids for save handling if n_iterations=0
    grid_crust_ocean = np.zeros((grid_ocean_timestep.nlat, grid_ocean_timestep.nlon))
    grid_sea_level = np.zeros((grid_ocean_timestep.nlat, grid_ocean_timestep.nlon))
    grid_height_ocean = np.zeros((grid_ocean_timestep.nlat, grid_ocean_timestep.nlon))

    # iteration according to TAMISIEA, 2010
    #
    #          equ. 11 <------------------------
    #             |                            |
    #             v                            |
    #  in --->  equ. 14 -> equa. 13 -> equ. 12 -
    #                      (equ.9)    (equ.8)
    #
    # modification: apply only sea-level equation (equation 11) in spherical harmonics

    #        - kffSL   <-----------------------
    #        |                                |
    #       SYN -                            SHA
    #           |                             |
    #           v                             |
    # in --->  gridRO  ->  dphi  ->   griddS  ----> out
    #
    # iteration 0:
    # no equation 11
    # set grid_sea_level:=0 -> global uniform ocean layer balancing the applied load 'gridLoad'
    # -> grid_crust_ocean = 0 (equ. 14)

    for iteration in range(0, n_iterations + 1):
        print(iteration)
        grid_crust_ocean[:, :] = 0
        if iteration > 0:
            # grid_height_ocean -> shc for equation 11

            height_ocean_shc = sh_analysis(Grid3DObject(grid=grid_height_ocean[None, :, :],
                                                        dates=np.array([dt.date(2000, 1, 1)]),
                                                        lon=grid_ocean_timestep.lon, lat=grid_ocean_timestep.lat),
                                           love_numbers=love_numbers, n_max=n_max)
            # subset = height_ocean_shc[0].cnm[:10, :10]
            # # Print in scientific notation like Fortran (E12.4)
            # print('cnm:')
            # for row in subset:
            #     print(" ".join(f"{val:12.4E}" for val in row))
            #
            # subset = height_ocean_shc[0].snm[:10, :10]
            # # Print in scientific notation like Fortran (E12.4)
            # print('snm:')
            # for row in subset:
            #     print(" ".join(f"{val:12.4E}" for val in row))

            # equation 11: relative sea-level (sea-level equation)
            sea_level_shc = SHObject(date=dt.date(2000, 1, 1),
                                     cnm=initial_shc.cnm + height_ocean_shc[0].cnm,
                                     snm=initial_shc.snm + height_ocean_shc[0].snm)

            # loading / self-attraction / rotational deformation
            # Get spherical harmonic coefficients
            sea_level_cnm = sea_level_shc.cnm.copy()
            sea_level_snm = sea_level_shc.snm.copy()

            # Degree-dependent scaling factor: shape (n_max+1, 1)
            n = np.arange(n_max + 1)[:, None]
            scaling_factor = (1 + k_lovenumber[:n_max + 1] - h_lovenumber[:n_max + 1]) / (2 * n + 1)
            factor_rho =  (3 * rho_water / rho_earth)

            # Apply rotational correction and scale
            sea_level_cnm[:n_max + 1, :] *= (scaling_factor + rotational_corr_cnm[:n_max + 1, :]) * factor_rho
            sea_level_snm[:n_max + 1, :] *= (scaling_factor + rotational_corr_snm[:n_max + 1, :]) * factor_rho

            # Transform back to grid
            shs_out = sh_synthesis([SHObject(date=dt.date(2000, 1, 1),
                                             cnm=sea_level_cnm,
                                             snm=sea_level_snm)],
                                   gridinfo=grid_info,
                                   love_numbers=love_numbers,
                                   n_max=n_max,
                                   ref_surface="spherical")
            grid_sea_level = shs_out.grid[0]

            # equation 14: apply ocean function in spatial domain for new ocean surface
            grid_crust_ocean = grid_sea_level * lo_mask.grid

        # equation 9: mass conservation in spatial domain
        sum_crust_ocean = global_weighted_sum(Grid2DObject(grid_crust_ocean, grid_ocean_timestep.lon,
                                                           grid_ocean_timestep.lat),
                                              ellips_radius)

        dphi = - (sum_load + sum_crust_ocean) / ocean_area
        print(dphi, sum_crust_ocean)

        # equation 8: update water column
        grid_height_ocean = grid_crust_ocean + dphi * lo_mask.grid
        # iteration end

    # only ocean or ocean and land part (gridSL-gridRO-gridLoad) from last iteration
    if only_ocean:
        grid_sea_level_pattern_out = grid_height_ocean
    else:
        grid_sea_level_pattern_out = grid_height_ocean + grid_sea_level - grid_crust_ocean

    return grid_sea_level_pattern_out


def global_weighted_sum(grid: Grid2DObject,
                        radius: float = get_constant('earths_radius_iers')) -> float:
    """
    Compute the global area weighted mean of input grid.

    Parameters
    ----------
    grid (Grid2DObject: Grid which is summed up weighted by area
    radius (float): Reference radius to use with the area function. Default set to earths_radius from constants

    Returns
    -------
    weighted sum (float)
    """
    area = grid.get_grid_area(radius)
    weighted_sum = np.nansum(area * grid.grid)
    return weighted_sum


def _init_rotational_correction(rotational_feedback: bool, n_max: int, k_love: np.ndarray):
    """Initialize rotational correction arrays.

    rotational deformation correction incl. tidal deformation (1+k_e^L)/(k^s^T-k_e^T)[1 + k_e^T - h_e^T]
    according to MH, 2014, Eq. 123
    the rotational correction is applied in equation 11 according to Volker Klemann
    by kffSL = kffSL + 3*rhoW/5/rhoE*rotcorr*kffSL
    """
    corr_cnm = np.zeros((n_max + 1, n_max + 1))
    corr_snm = np.zeros((n_max + 1, n_max + 1))

    if rotational_feedback:
        # only for C21, S21
        coeff = (1.0 + k_love[2]) / (0.9667 - 0.2955) * (1.0 + 0.2955 - 0.5984)
        corr_cnm[2, 1] = coeff
        corr_snm[2, 1] = coeff
    return corr_cnm, corr_snm

# def calc_sle(
#     grid_ocean: Grid3DObject,
#     *,
#     n_iterations: int = 2,
#     n_max: int = 180,
#     love_numbers: Dict[str, np.ndarray],
#     rotational_feedback: bool = True,
#     only_ocean: bool = True,
#     lo_mask: Grid2DObject,
# ) -> "Grid3DObject":
#     """
#     Calculate Sea-Level Pattern for Surface Load on grid.
#
#     Parameters
#     ----------
#     grid_ocean : Grid3DObject
#         Grid storing the ocean mass.
#     n_iterations : int, optional
#         Number of iterations, by default 2.
#     n_max : int, optional
#         Maximum degree and order for SHA and SHS.
#     love_numbers : dict
#         Love numbers for l, k, and h.
#     rotational_feedback : bool, optional
#         Whether rotational feedback should be considered, by default True.
#     only_ocean : bool, optional
#         Whether to mask output to ocean only, by default True.
#     lo_mask : Grid2DObject
#         Land-ocean mask.
#
#     Returns
#     -------
#     Grid3DObject
#         Calculated sea-level pattern.
#     """
#     # --- Constants ---
#     ellips_radius = ellipsoid_radius(45.0 * get_constant("deg_2_rad"))
#     rho_water = get_constant("water_density")
#     rho_earth = get_constant("earths_density")
#
#     # --- Love numbers ---
#     l_love = np.asarray(love_numbers["l"])
#     k_love = np.asarray(love_numbers["k"])
#     h_love = np.asarray(love_numbers["h"])
#
#     # --- Rotational feedback correction ---
#     rotational_corr_cnm, rotational_corr_snm = _init_rotational_correction(
#         rotational_feedback, n_max, l_love
#     )
#
#     # --- Ocean area ---
#     ocean_area = global_weighted_sum(lo_mask, ellips_radius)
#
#     # --- Initial spherical harmonic coefficients ---
#     initial_shc = sh_analysis(grid_ocean, love_numbers=love_numbers, n_max=n_max)
#
#     # --- Output grid ---
#     grid_sea_level_pattern_out = Grid3DObject(grid=np.zeros(grid_ocean.shape),
#                                               dates=grid_ocean.dates,
#                                               lon=grid_ocean.lon,
#                                               lat=grid_ocean.lat)
#     # Compute sea-level pattern for each time step
#     for t in range(grid_ocean.ntime):
#         grid_ocean_t = grid_ocean.to_Grid2DObject(t)
#         grid_sea_level_pattern_out.grid[t, :, :] = _compute_single_timestep(
#             grid_ocean=grid_ocean_t,
#             lo_mask=lo_mask,
#             ellips_radius=ellips_radius,
#             love_numbers=love_numbers,
#             rot_corr_cnm=rotational_corr_cnm,
#             rot_corr_snm=rotational_corr_snm,
#             n_max=n_max,
#             n_iterations=n_iterations,
#             ocean_area=ocean_area,
#             initial_shc=initial_shc[t],
#             only_ocean=only_ocean)
#     return grid_sea_level_pattern_out
