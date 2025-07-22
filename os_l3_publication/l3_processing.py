#!/usr/bin/env python

from typing import Union, Tuple, Optional
from .io import read_mask
import numpy as np


def prepare_land_ocean_masks(file_land_ocean_mask: str, lat_land_ocean_mask : Optional[np.ndarray],
                             file_greenland_mask: Optional[str]=None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:

    land_ocean_mask = read_mask(file_land_ocean_mask)
    land_ocean_mask = land_ocean_mask.filled(0)
    if  file_greenland_mask is not None:
         greenland_mask = read_mask(file_greenland_mask)
         greenland_mask = greenland_mask.filled(0)
         id_antarctica = np.nonzeros(lat_land_ocean_mask>=-60)[0]

         no_ice_mask = land_ocean_mask ^ greenland_mask
         no_ice_mask[id_antarctica,:] = False
         return land_ocean_mask, no_ice_mask
    else:
        return land_ocean_mask


def tws_processing(input_ewh_grid: np.ndarray, land_ocean_mask: np.ndarray, no_ice_mask : Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:

    # estimate uncertainty in the form of ocean std
    ewh_grid_ocean = input_ewh_grid * ~land_ocean_mask
    std_per_timestep = np.nanstd(ewh_grid_ocean, dim = [1,2])
    std_tws = np.broadcast_to(std_per_timestep[:, np.newaxis, np.newaxis], input_ewh_grid.shape)
    std_tws = std_tws*1000 # units mm
    # mask out ocean and possible ice
    if no_ice_mask is not None:
        tws = (input_ewh_grid * no_ice_mask)*1000 # units mm

    else:
        tws = (input_ewh_grid * land_ocean_mask)*1000 # units mm

    return tws, std_tws


def obp_processing(input_ewh_grid: np.ndarray, land_ocean_mask: np.ndarray)-> Tuple[np.ndarray, np.ndarray]:
    # estimate uncertainty in the form of ocean std
    ewh_grid_ocean = input_ewh_grid * ~land_ocean_mask
    std_per_timestep = np.nanstd(ewh_grid_ocean, dim = [1,2])
    std_obp = np.broadcast_to(std_per_timestep[:, np.newaxis, np.newaxis], input_ewh_grid.shape)

    # change units to hPa for ocean data
    obp = input_ewh_grid * rho_water * g /100 # Units hPa, rho_water and g from the global constants file
    std_obp = std_obp* rho_water * g /100 # Units hPa, rho_water and g from the global constants file
    return obp, std_obp


def ice_processing():
    # Martins input
    return 1
