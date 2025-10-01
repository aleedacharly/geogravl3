#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Main module."""

from typing import Dict, Union, List
import numpy as np

from os_l3_publication.processing.l3_processing import tws_processing, prepare_land_ocean_masks, im_processing
from os_l3_publication.processing.sh_synthesis import sh_synthesis
from os_l3_publication.processing.gia_correction import reduce_gia_model
from .io import read_folder_gfc, read_grid_definition, read_mask, SHObject, read_load_love_numbers
from os_l3_publication.processing.run_filter import run_filter
from os_l3_publication.processing.timeseries import remove_mean_sh
from .utils import datetime_to_date_float
# from .utils import create_logger
from .config import Config
from os_l3_publication.processing.grid_objects import Grid3DObject, Grid3DIceObject


class ResultObjects:
    """
    Define an object to store all intermediate results.

    Attributes
    ----------
    type (str): either shc or grid
    name (str): describing latest processing step
    value: Value of latest processing step, either List[SHObject], Grid3DObject,
            or Dict[str, Union[Grid3DObject (for TWS and OBP), Grid3DIceObject (for ice)]]
    filter_name (str): name of the applied filter for this processing line. None before filtering
    domain (str): domain name after the domain specific processing

    """

    def __init__(self, type: str = None,
                 name: str = None,
                 value: Union[List[SHObject], Grid3DObject, Dict[str, Union[Grid3DObject, Grid3DIceObject]]] = None,
                 filter_name: str = None,
                 domain: str = None
                 ):
        """
        Initialize a ResultObject instance.

        Attributes:
        type: Category in which the results fall, either 'shc' or 'grid'
        name: Specific name related to the processing step, should be self-explanatory
        filter_name: Name of the applied filter, None before filtering
        domain: Name of the domain, None before domain specific stuff
        value: Result to be stored, either list
        """
        self.type = type
        self.name = name
        self.value = value
        self.filter_name = filter_name
        self.domain = domain


def run_pipeline(*, config_dict: dict):
    """
    Execute the pipeline with a provided configuration dictionary and set up logging.

    This function initializes and configures the pipeline by accepting a configuration
    dictionary, validating, and transforming it into the required format. It also sets up
    logging for both file output and console output using the provided settings in the
    configuration.

    Parameters:
        config_dict (dict): Dictionary containing pipeline configurations. This must
        adhere to the structure and types expected by the `Config` class.

    Raises:
        Exception: If there is an issue with validating, setting up the configuration,
        or initializing the logging pipeline, an exception is raised that includes
        details of the underlying issue.
    """
    try:
        config_dict = Config(**config_dict).model_dump(by_alias=True)

        # logger function
        # logger = create_logger(config_dict)

        # logger.info(f"Starting os l3 pipeline with the following configuration: {config_dict}")
    except Exception as e:
        raise Exception(f"Failed to start os l3 pipeline => {e}") from e

    # Check the config for its consistency
    check_configuration(config_dict)

    results = []

    # read input files into a list of SH coefficient Objects
    input_shc = read_folder_gfc(config_dict["default_settings"]["input_folder"],
                                config_dict["optional_settings"]["max_degree"])
    # set up a dictionary to store the results
    results = [ResultObjects('shc', 'input_data', input_shc)]

    # Reduce mean field
    times = datetime_to_date_float(np.array([s.date for s in results[0].value]))
    mean_field_dict = remove_mean_sh(times, results[0].value)
    results = [ResultObjects('shc', 'reduced_mean', mean_field_dict['sh_demeaned'])]

    config_dict["optional_settings"]["domain"] = ['all', 'greenland']
    config_dict["optional_settings"]["filter"] = ['DDK3', 'DDK5']
    # filtering with all filters provided in the config file
    flag_nofilt = any(
        domain in ice
        for domain in config_dict["optional_settings"]["domain"]
        for ice in ["ice", "greenland", "antarctica"]
    )

    filters = config_dict["optional_settings"]["filter"]
    if filters is not None:
        new_results = []
        new_results.extend([ResultObjects('shc', 'filtered',
                                          run_filter(f,
                                                     results[0].value,
                                                     config_dict["optional_settings"]["max_degree"]),
                                          filter_name=f)
                            for f in filters])

        if flag_nofilt:
            new_results.append(ResultObjects('shc', 'filtered',
                                             results[0].value,
                                             filter_name='nofilt'))
        results = new_results
    elif flag_nofilt:
        results = [ResultObjects('shc', 'filtered',
                                 results[0].value,
                                 filter_name='nofilt')]

    # replacement of c20
    # tbd

    # substract GIA model
    if config_dict["optional_settings"]["gia_model"] is not None:

        new_results = []
        for r in results:
            output_shc = reduce_gia_model(config_dict["optional_settings"]["gia_model"],
                                          r.value)
            new_results.append(ResultObjects('shc', 'gia_reduced',
                                             output_shc, filter_name=r.filter_name))
        results = new_results

    # insert coefficients of geocentre motion
    # substract aliasing signal 161d period

    # SH synthesis
    if any(domain in land_ocean
           for domain in config_dict["optional_settings"]["domain"]
           for land_ocean in ["all", "land", "ocean"]):
        grid_info = read_grid_definition(config_dict["optional_settings"]["grid"])
        load_love_numbers = read_load_love_numbers(config_dict["optional_settings"]["love_numbers"])

        new_results = []
        for r in results:
            if r.filter_name == 'nofilt':
                new_results.append(r)
            else:
                output_grid = sh_synthesis(r.value,
                                           grid_info,
                                           load_love_numbers,
                                           config_dict["optional_settings"]["max_degree"],
                                           config_dict["optional_settings"]["reference_surface"])
                new_results.append(ResultObjects('grid', 'shs',
                                                 output_grid, filter_name=r.filter_name))
        results = new_results

    # Prepare TWS
    new_results = []
    if any(domain in land
           for domain in config_dict["optional_settings"]["domain"]
           for land in ["all", "land"]):
        oo_mask = read_mask(config_dict["optional_settings"]["open_ocean_mask"])
        if 'land' in config_dict["optional_settings"]["domain"]:
            lo_mask_all, lo_mask = prepare_land_ocean_masks(config_dict["optional_settings"]["land_ocean_mask"],
                                                            config_dict["optional_settings"]["land_ice_mask"])
            for r in results:
                if r.filter_name == 'nofilt':
                    continue
                tws, tws_std = tws_processing(r.value,
                                              lo_mask,
                                              oo_mask,
                                              'land')
                new_results.append(ResultObjects('grid', 'shs',
                                                 {'tws': tws, 'tws_std': tws_std},
                                                 filter_name=r.filter_name,
                                                 domain='land'))

        elif 'all' in config_dict["optional_settings"]["domain"]:
            lo_mask = np.ones((results[0].value.nlat, results[0].value.nlat))

            for r in results:
                if r.filter_name == 'nofilt':
                    continue
                tws, tws_std = tws_processing(r.value,
                                              lo_mask,
                                              oo_mask,
                                              'all')
                new_results.append(ResultObjects('grid', 'shs',
                                                 {'tws': tws, 'tws_std': tws_std},
                                                 filter_name=r.filter_name,
                                                 domain='all'))

    # Prepare OBP

    # Prepare IM
    if any(domain in ice
           for domain in config_dict["optional_settings"]["domain"]
           for ice in ["ice", "greenland", "antarctica"]):
        result_nofilt = [r for r in results if r.filter_name == "nofilt"][0]
        load_love = read_load_love_numbers(config_dict["optional_settings"]["love_numbers"])
        if any(domain in ice
               for domain in config_dict["optional_settings"]["domain"]
               for ice in ["ice", "greenland"]):
            im, im_std = im_processing(result_nofilt.value,
                                       config_dict["optional_settings"]["sensitivity_kernel_greenland"],
                                       load_love)
            new_results.append(ResultObjects('grid', 'shs',
                                             {'im': im, 'im_std': im_std},
                                             filter_name='nofilt',
                                             domain='greenland'))
        if any(domain in ice
               for domain in config_dict["optional_settings"]["domain"]
               for ice in ["ice", "antarctica"]):
            im, im_std = im_processing(result_nofilt.value,
                                       config_dict["optional_settings"]["sensitivity_kernel_antarctica"],
                                       load_love)
            new_results.append(ResultObjects('grid', 'shs',
                                             {'im': im, 'im_std': im_std},
                                             filter_name='nofilt',
                                             domain='antarctica'))

    # result = new_results


def check_configuration(config_dict: Dict):
    """
    Check consistency of the config definition prior to further processing.

    Parameters
    ----------
    config_dict (dict): dictionary storing the configuration provided by the config file

    """
    # Check if land_ocean_mask is required, depending on domain
    # if yes, if its is matching the grid definition in grid
    if any(domain in config_dict["optional_settings"]['domain'] for domain in ['land', 'ocean']):
        land_ocean_mask = read_mask(config_dict["optional_settings"]['land_ocean_mask'])
        grid_definition = read_grid_definition(config_dict["optional_settings"]["grid"])
        if land_ocean_mask.shape != (grid_definition['xsize'], grid_definition['xsize']):
            raise ValueError(f"The grid size of the required land-ocean mask"
                             f" {config_dict["optional_settings"]['land_ocean_mask']} does not match the grid "
                             f"dimensions for the output provided in {config_dict["optional_settings"]["grid"]}")

    # check if the shape of the optional land-ice mask matches the shape of the land-ocean-mask
    if config_dict["optional_settings"]['land_ice_mask'] is not None:
        land_ocean_mask = read_mask(config_dict["optional_settings"]['land_ocean_mask'])
        land_ice_mask = read_mask(config_dict["optional_settings"]['land_ice_mask'])
        if land_ocean_mask.shape != land_ice_mask.shape:
            raise ValueError(f"The grid size of the land-ice mask "
                             f"{config_dict["optional_settings"]['land_ice_mask']} does not match the grid "
                             f"size of the land-ocean mask {config_dict["optional_settings"]["land_ocean_mask"]}")

    # Check maxDegree of GIA model against maxDegree, tbd when GIA model input has been clarified

    return
