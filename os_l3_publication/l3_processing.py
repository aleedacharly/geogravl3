#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""L3 functions for os_l3_publication package."""
from typing import Union, Tuple, Optional
import numpy as np

from .io import read_mask
from .grid_objects import Grid2DObject, Grid3DObject


def prepare_land_ocean_masks(file_land_ocean_mask: str,
                             file_ice_mask: Optional[str] = None) \
                            -> Union[Grid2DObject, Tuple[Grid2DObject, Grid2DObject]]:
    """
    Prepare land-ocean (and ice) mask.

    If an ice mask is provided, the ice regions are also masked out.

    Parameters
    ----------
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
            print(f"WARNING: {file_land_ocean_mask} and {file_ice_mask} do not have the same dimensions!"
                  f" {file_ice_mask} is ignored")
            return land_ocean_mask
    else:
        return land_ocean_mask


def tws_processing(input_ewh_grid: Grid3DObject, land_ocean_mask: Grid2DObject) \
        -> Tuple[Grid3DObject, Grid3DObject]:
    """
    Process TWS and TWS uncertainties.

    - Masking out the ocean and possibly ice covered regions
    - Estimating uncertainties

    Parameters
    ----------
    input_ewh_grid: Grid3DObject, filtered global ewh grid in the unit meter, [t x n x m]
    land_ocean_mask: Grid2DObject, land-ocean(-ice) mask

    Returns
    -------
    tws: Grid3DObject, Masked out tws field
    std_tws: Grid3DObject, tws standard deviation
    """
    if input_ewh_grid.same_coords(land_ocean_mask):
        # estimate uncertainty in the form of ocean std
        ewh_grid_ocean = input_ewh_grid.grid * ~land_ocean_mask.grid
        std_per_timestep = np.nanstd(ewh_grid_ocean, dim=[1, 2])
        std_tws = np.broadcast_to(std_per_timestep[:, np.newaxis, np.newaxis], input_ewh_grid.shape)
        std_tws = Grid3DObject(std_tws * 1000,  # units mm
                               input_ewh_grid.lon, input_ewh_grid.lat, input_ewh_grid.dates)

        # mask out ocean and possible ice
        tws = Grid3DObject((input_ewh_grid.grid * land_ocean_mask.grid)*1000,  # units mm
                           input_ewh_grid.lon, input_ewh_grid.lat, input_ewh_grid.dates)
    else:
        raise ValueError(
            "Grid shape of EWH and land-ocean mask does not match ")

    return tws, std_tws


# resources obp_processing(input_ewh_grid: np.ndarray, land_ocean_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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
# resources ice_processing():
#     # Martins input
#     return 1


# resources solve_sea_level_equation(ocean_mask: Grid2DObject, number_iterations: int)
