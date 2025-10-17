#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""L3 functions for os_l3_publication package."""
from logging import Logger
from typing import Union, Tuple, Optional
import numpy as np

from ...processing.timeseries import apply_harmonic_components_grid, FitConfig, gaussian_filter_grid
from ...datamodels.grids import Grid2DObject, Grid3DObject, Grid3DIceObject
from ...utils.utils import get_constant
from ...io.readers import read_mask, read_nc
from ...datamodels.shc import SHObject


def prepare_land_ocean_masks(logger: Logger,
                             file_land_ocean_mask: str,
                             file_ice_mask: Optional[str] = None,
                             ) \
                             -> Union[Grid2DObject, Tuple[Grid2DObject, Grid2DObject]]:
    """
    Prepare land-ocean (and ice) mask.

    If an ice mask is provided, the ice regions are also masked out.

    Parameters
    ----------
    logger: Logger, logger object to log the error messages
    file_land_ocean_mask: str, file name from config file
    file_ice_mask: str, file name from config file

    Returns
    -------
    land_ocean_mask: np.ndarray(bool), containing the land-ocean mask
    no_ice_mask: np.ndarray(bool), containing the land-ocean mask,
        excluding the ice covered regions Greenland and Antarctica

    """
    land_ocean_mask = read_mask(file_land_ocean_mask)

    if file_ice_mask is not None:
        ice_mask = read_mask(file_ice_mask)
        if land_ocean_mask.same_coords(ice_mask):
            no_ice_mask = Grid2DObject(land_ocean_mask.grid ^ ice_mask.grid, land_ocean_mask.lon, land_ocean_mask.lat)
            return land_ocean_mask, no_ice_mask
        else:
            # Comment to do: Once the grid conversion is ready, this could be tried first
            logger.warning(f"WARNING: {file_land_ocean_mask} and {file_ice_mask} do not have the same dimensions!"
                           f" {file_ice_mask} is ignored")
            return land_ocean_mask
    else:
        return land_ocean_mask


def tws_processing(logger: Logger,
                   input_ewh_grid: Grid3DObject,
                   land_mask: Grid2DObject,
                   ocean_mask: Grid2DObject,
                   domain: str) \
                   -> Tuple[Grid3DObject, Grid3DObject]:
    """
    Process TWS and TWS uncertainties.

    - Masking out the ocean and possibly ice covered regions
    - Estimating uncertainties

    Parameters
    ----------
    logger: Logger, logger object to log the error messages
    input_ewh_grid: Grid3DObject, filtered global ewh grid in the unit meter, [t x n x m]
    land_mask: Grid2DObject, land-mask [n x m] 1 for the land grid points, 0 everywhere else
    ocean_mask: Grid2DObject, ocean-mask [n x m] 1 for the ocean grid points needed for the std, 0 everywhere else
    domain: either "all" - no land-mask applied, or "land" - land-mask applied

    Returns
    -------
    tws: Grid3DObject, Masked out tws field
    std_tws: Grid3DObject, tws standard deviation
    """
    # estimate uncertainty in the form of ocean std
    ewh_grid_ocean = Grid3DObject(grid=input_ewh_grid.grid * ocean_mask.grid, dates=input_ewh_grid.dates,
                                  lon=input_ewh_grid.lon, lat=input_ewh_grid.lat)

    cfg = FitConfig(include_mean=True, trend=True, annual=True, semiannual=True)
    ewh_grid_ocean_reduced_dict = apply_harmonic_components_grid(logger=logger, grid3d=ewh_grid_ocean, components=cfg)
    ewh_grid_ocean_reduced = ewh_grid_ocean_reduced_dict['output'].grid
    std_per_timestep = np.nanstd(ewh_grid_ocean_reduced, axis=(1, 2))
    std_tws = np.broadcast_to(std_per_timestep[:, np.newaxis, np.newaxis], input_ewh_grid.shape)
    std_tws_grid = Grid3DObject(std_tws * 1000,  # units mm
                                input_ewh_grid.dates, input_ewh_grid.lon, input_ewh_grid.lat)

    if domain == 'land':
        # mask out ocean and possible ice
        tws = Grid3DObject((input_ewh_grid.grid * land_mask.grid) * 1000,  # units mm
                           input_ewh_grid.dates, input_ewh_grid.lon, input_ewh_grid.lat)
    else:
        tws = Grid3DObject((input_ewh_grid.grid) * 1000,  # units mm
                           input_ewh_grid.dates, input_ewh_grid.lon, input_ewh_grid.lat)
    return tws, std_tws_grid


def im_processing(
                  logger: Logger,
                  shc: list[SHObject],
                  file_name_sensitivity_kernel: str,
                  love_numbers: dict) -> Tuple[Grid3DIceObject, Grid3DIceObject]:
    """
    Process ice mass IM.

    Parameters
    ----------
    logger (Logger): logger object
    shc (list[SHObjects]): list SHObjects
    file_name_sensitivity_kernel (str): name to sensitivity kernel file
    love_numbers (dict): dictionary containing load love numbers


    Returns
    -------
    Grid3DIceObject of im results
    """
    # read sensitivity kernel
    sensitivity_kernel_nc = read_nc(file_name=file_name_sensitivity_kernel)
    sens_kernel = sensitivity_kernel_nc['Eta']['value']

    # Check for max degrees of coefficients and sensitivity kernel
    n_max_sens_kernel = np.sqrt(sens_kernel.shape[0]) - 1
    n_max = shc[0].get_max_degree()
    if n_max < n_max_sens_kernel:  # Reduce max degree of sensitivity kernels
        sens_kernel = sens_kernel[sensitivity_kernel_nc['degrees'] <= n_max, :]
    elif n_max > n_max_sens_kernel:
        logger.warning(""f'WARNING: maximum degree of data {n_max} is larger than maximum degree {n_max_sens_kernel} '
                       f'of sensitivity kernels! Reduced to  {n_max_sens_kernel}')
        shc_reduced = reduce_max_degree_SHObject(shc=shc, n_max=n_max_sens_kernel)
        shc = shc_reduced
        n_max = n_max_sens_kernel

    # Factor for conversion to surface mass density
    M = get_constant('geocentric_gravitational_constant_iers') / get_constant('gravitational_constant_iers')
    r = get_constant('earths_radius_iers')
    factor_smd = np.array([M / (4 * np.pi * r ** 2) * (2 * n + 1) / (1 + love_numbers["k"][n])
                           for n in range(0, n_max + 1)])
    shc_surface_mass_density = [SHObject(s.date,
                                         s.cnm * factor_smd[:, None],
                                         s.snm * factor_smd[:, None])
                                for s in shc]

    vectorized_shc = reformat_shc(shc=shc_surface_mass_density)

    # Apply sensitivity kernel
    im_mass_vectorized = (4 * np.pi * r ** 2) * sens_kernel.T @ vectorized_shc

    # reformat to grid
    dates = np.array([s.date for s in shc])
    im_grid_object = reformat_im_grid(im=im_mass_vectorized,
                                      mask_grid_number=sensitivity_kernel_nc["Mask_masconnumbers"]['value'],
                                      area=sensitivity_kernel_nc["area"]['value'],
                                      dates=dates,
                                      x=sensitivity_kernel_nc["x"]['value'],
                                      y=sensitivity_kernel_nc["y"]['value'],
                                      lon=sensitivity_kernel_nc["lon"]['value'],
                                      lat=sensitivity_kernel_nc["lat"]['value'],
                                      projection=sensitivity_kernel_nc["crs"]['attributes'])
    # estimate uncertainty
    cfg = FitConfig(include_mean=True, trend=True, annual=True, semiannual=True, quadratic=True,
                    period161_cos=True, period161_sin=True)
    im_grid_object_deterministic_reduced = apply_harmonic_components_grid(logger=logger,
                                                                          grid3d=im_grid_object,
                                                                          components=cfg)['output']
    im_grid_object_gauss_smoothed = gaussian_filter_grid(grid3d=im_grid_object_deterministic_reduced,
                                                         sigma=0.25,
                                                         cutdist=0.75)

    im_grid_gauss_smoothed = im_grid_object_gauss_smoothed.grid
    im_grid_std_per_grid = np.std(im_grid_gauss_smoothed, axis=0)
    std_im = np.broadcast_to(im_grid_std_per_grid[np.newaxis, :, :], im_grid_gauss_smoothed.shape)
    im_std_grid_object = Grid3DIceObject(grid=std_im,
                                         dates=im_grid_object.dates,
                                         lon=im_grid_object.lon,
                                         lat=im_grid_object.lat,
                                         x=im_grid_object.x,
                                         y=im_grid_object.y,
                                         projection=im_grid_object.projection
                                         )
    return im_grid_object, im_std_grid_object


def reduce_max_degree_SHObject(shc: list[SHObject], n_max: int):
    """
    Reduce the maximum degree and order of all SHObjects in the list to n_max.

    Parameters
    ----------
    shc (list[SHObjects]): list SHObjects
    n_max (int): Max degree

    Returns
    -------
    list[SHObjects]
    """
    shc_reduced = [SHObject(s.date, s.cnm[0:n_max + 1, 0:n_max + 1], s.snm[0:n_max + 1, 0:n_max + 1]) for s in shc]
    return shc_reduced


def reformat_shc(shc: list[SHObject]) -> np.ndarray:
    """
    Reformate/vectorizes sh coefficients for matrix multiplication order wise.

    Example:
    c = np.array([[1,0,0],
              [2,3,0],
              [4,5,6]])

    s = np.array([[0,0,0],
              [0,7,0],
              [0,8,9]])

    coefficients_vector = [1 2 4 3 7 5 8 6 9]

    Parameters
    ----------
    shc (list[SHObjects]): the list of all SHObjects in which the cnm and snm are stored to be reformated
                            t length of the list (number of timesteps), n_max max degree of cnm and snm

    Returns
    -------
    np.ndarray size [(n_max+1)**2, t]

    """
    n_max = shc[0].get_max_degree()
    coefficients_vector = np.zeros(((n_max + 1) ** 2, len(shc)))
    for ii, s in enumerate(shc):
        k = 0  # position index
        cnm = s.cnm
        snm = s.snm
        # first column of c
        for i in range(n_max + 1):
            coefficients_vector[k, ii] = cnm[i, 0]
            k += 1

        # remaining columns
        for j in range(1, n_max + 1):
            # diagonal pair
            coefficients_vector[k, ii] = cnm[j, j]
            k += 1
            coefficients_vector[k, ii] = snm[j, j]
            k += 1

            # sub-diagonal pairs
            for i in range(j + 1, n_max + 1):
                coefficients_vector[k, ii] = cnm[i, j]
                k += 1
                coefficients_vector[k, ii] = snm[i, j]
                k += 1
    return coefficients_vector


def reformat_im_grid(im: np.ndarray,
                     mask_grid_number: np.ndarray,
                     area: np.ndarray,
                     dates: np.ndarray,
                     x: np.ndarray,
                     y: np.ndarray,
                     lon: np.ndarray,
                     lat: np.ndarray,
                     projection: dict) -> Grid3DIceObject:
    """
    Reformats the vectorized results into grid.

    Parameters
    ----------
    im (np.array): Vectorized results, each column one solution, each row one grid cell
    mask_grid_number (np.array): A 2D array containing the grid numbers to lines of im [n x m].
    area (np.array): A 2D array containing the grid areas of the grid [n x m].
    dates (np.array): dates of the solutions, in datetime.date
    x (np.array): A 1D array containing the x coordinates [m].
    y (np.array): A 1D array containing the y coordinates [n].
    lon (np.array): A 2D array containing the longitude coordinates of the grid [n x m].
    lat (np.array): A 2D array containing the latitude coordinates of the grid [n x m]
    projection (dict): Dictionary storing projection parameters

    Returns
    -------
    Grid3DIceObject
    """
    im_grid = np.zeros((im.shape[1], len(y), len(x))) * np.nan

    grid_numbers = np.unique(mask_grid_number[mask_grid_number > 0])
    for num in grid_numbers:
        id_grid = np.nonzero(mask_grid_number == num)
        im_gridcell = im[num - 1, :] / area[id_grid[0], id_grid[1]]
        im_grid[:, id_grid[0], id_grid[1]] = im_gridcell[:, None]

    im_grid_output = Grid3DIceObject(im_grid, dates, x, y, lat, lon, projection)

    return im_grid_output

# def obp_processing(input_ewh_grid: np.ndarray, land_ocean_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
#     # estimate uncertainty in the form of ocean std
#     ewh_grid_ocean = input_ewh_grid * ~land_ocean_mask
#     std_per_timestep = np.nanstd(ewh_grid_ocean, dim=[1, 2])
#     std_obp = np.broadcast_to(std_per_timestep[:, np.newaxis, np.newaxis], input_ewh_grid.shape)
#
#     # change units to hPa for ocean data
#     rho_water = 1000  # to be taken from the constants
#     g = 9.81  # to be taken from the constants
#     obp = input_ewh_grid * rho_water * g / 100  # Units hPa, rho_water and g from the global constants file
#     std_obp = std_obp * rho_water * g / 100  # Units hPa, rho_water and g from the global constants file
#     return obp, std_obp
#
#
# def ice_processing():
#     # Martins input
#     return 1


# def solve_sea_level_equation(ocean_mask: Grid2DObject, number_iterations: int)
