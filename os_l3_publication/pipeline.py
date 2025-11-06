#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Main module."""

from typing import Dict, Union, List
import numpy as np

from os_l3_publication.processing.grid_processing.l3_processing import (
    tws_processing, im_processing, obp_processing
)
from os_l3_publication.processing.grid_processing.remove_coseismic import get_eq_filenames
from os_l3_publication.processing.spherical_harmonics.sh_synthesis import sh_synthesis
from os_l3_publication.processing.shc_processing.gia_correction import reduce_gia_model
from os_l3_publication.processing.shc_processing.run_filter import run_filter
from os_l3_publication.processing.shc_processing.s2_aliased_signal import remove_s2_aliased_signal
from os_l3_publication.processing.timeseries import remove_mean_sh
from os_l3_publication.datamodels.grids import Grid3DObject, Grid3DIceObject
from os_l3_publication.datamodels.shc import SHObject
from os_l3_publication.io.readers import read_folder_gfc, read_grid_definition, read_load_love_numbers
from os_l3_publication.utils.utils import create_logger
from os_l3_publication.utils.date_utils import datetime_to_date_float, reference_period_2_datetime
from os_l3_publication.config import Config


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
    logger = None
    try:
        config_dict = Config(**config_dict).model_dump(by_alias=True)

        logger = create_logger(config_dict)

        logger.info(f"Starting os l3 pipeline with the following configuration: {config_dict}")
    except Exception as e:
        message = f"Failed to start os l3 pipeline => {e}"
        if logger is not None:
            logger.error(message)
        raise Exception(message) from e

    # read input files into a list of SH coefficient Objects
    input_shc = read_folder_gfc(file_list=config_dict["default_settings"]["input_folder"],
                                max_degree=config_dict["optional_settings"]["max_degree"],
                                logger=logger)
    # set up a dictionary to store the results
    results = [ResultObjects('shc', 'input_data', input_shc)]

    # Reduce mean field
    times = datetime_to_date_float(np.array([s.date for s in results[0].value]))
    ref_period = reference_period_2_datetime(config_dict["optional_settings"]["time_mean"])
    if len(ref_period) == 2:
        mean_field_dict = remove_mean_sh(logger=logger, times=times, sh_list=results[0].value,
                                         start_idx=ref_period[0], end_idx=ref_period[1])
    elif len(ref_period) == 1:
        mean_field_dict = remove_mean_sh(logger=logger, times=times, sh_list=results[0].value,
                                         start_idx=ref_period[0], end_idx=ref_period[0])
    else:
        mean_field_dict = remove_mean_sh(logger=logger, times=times, sh_list=results[0].value)

    results = [ResultObjects('shc', 'reduced_mean', mean_field_dict['sh_demeaned'])]

    config_dict["optional_settings"]["domain"] = ['all', 'greenland']
    config_dict["optional_settings"]["filter"] = ['DDK3', 'DDK5']
    # filtering with all filters provided in the config file
    logger.info("Filtering with all filters provided in the config file")
    flag_nofilt = any(
        domain in ice
        for domain in config_dict["optional_settings"]["domain"]
        for ice in ["ice", "greenland", "antarctica"]
    )

    filters = config_dict["optional_settings"]["filter"]
    if filters is not None:
        new_results = []
        new_results.extend([ResultObjects('shc', 'filtered',
                                          run_filter(filter_name=f,
                                                     input_shc=results[0].value,
                                                     lmax=config_dict["optional_settings"]["max_degree"],
                                                     logger=logger),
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

    # subtract GIA model
    if config_dict["optional_settings"]["gia_model"] is not None:
        logger.info("Subtracting GIA model")

        new_results = []
        for r in results:
            output_shc = reduce_gia_model(config_dict["optional_settings"]["gia_model"],
                                          r.value)
            new_results.append(ResultObjects('shc', 'gia_reduced',
                                             output_shc, filter_name=r.filter_name))
        results = new_results

    # insert coefficients of geocentre motion

    # subtract aliasing signal 161d period
    if config_dict["optional_settings"]["remove_s2_aliased_signal"]:
        logger.info("Remove s2 aliased signal (161-day period)")

        new_results = []
        for r in results:

            if len(ref_period) == 2:
                output_shc = remove_s2_aliased_signal(logger=logger,
                                                      shc=r.value,
                                                      start_idx=ref_period[0],
                                                      end_idx=ref_period[0])
            elif len(ref_period) == 1:
                logger.warning("WARNING: s2 aliased signal cannot be estimated from a single reference month! "
                               "Estimated from the whole time series")
                output_shc = remove_s2_aliased_signal(logger=logger, shc=r.value)
            else:
                output_shc = remove_s2_aliased_signal(logger=logger, shc=r.value)
            new_results.append(ResultObjects('shc', 's2_removed',
                                             output_shc, filter_name=r.filter_name))
        results = new_results

    # SH synthesis
    if any(domain in land_ocean
           for domain in config_dict["optional_settings"]["domain"]
           for land_ocean in ["all", "land", "ocean"]):
        logger.info("SH synthesis")
        grid_info = read_grid_definition(file_name=config_dict["optional_settings"]["grid"])
        load_love_numbers = read_load_love_numbers(file_name=config_dict["optional_settings"]["love_numbers"])

        new_results = []
        for r in results:
            if r.filter_name == 'nofilt':
                new_results.append(r)
            else:
                output_grid = sh_synthesis(logger=logger,
                                           shc=r.value,
                                           gridinfo=grid_info,
                                           love_numbers=load_love_numbers,
                                           n_max=config_dict["optional_settings"]["max_degree"],
                                           ref_surface=config_dict["optional_settings"]["reference_surface"])
                new_results.append(ResultObjects('grid', 'shs',
                                                 output_grid, filter_name=r.filter_name))
        results = new_results

    # Prepare TWS
    new_results = []
    if any(domain in land
           for domain in config_dict["optional_settings"]["domain"]
           for land in ["all", "land"]):
        list_earthquakes_filenames = get_eq_filenames(config_dict["optional_settings"]["earthquake"])
        if 'land' in config_dict["optional_settings"]["domain"]:

            for r in results:
                if r.filter_name == 'nofilt':
                    continue
                tws, tws_std = tws_processing(logger=logger,
                                              input_ewh_grid=r.value,
                                              file_land_ocean_mask=config_dict["optional_settings"]["land_ocean_mask"],
                                              domain='land',
                                              file_ice_mask=config_dict["optional_settings"]["land_ice_mask"],
                                              list_earthquakes=list_earthquakes_filenames)
                new_results.append(ResultObjects('grid', 'shs',
                                                 {'tws': tws, 'tws_std': tws_std},
                                                 filter_name=r.filter_name,
                                                 domain='land'))

        elif 'all' in config_dict["optional_settings"]["domain"]:
            for r in results:
                if r.filter_name == 'nofilt':
                    continue
                tws, tws_std = tws_processing(logger=logger,
                                              input_ewh_grid=r.value,
                                              file_land_ocean_mask=config_dict["optional_settings"]["land_ocean_mask"],
                                              domain='all',
                                              list_earthquakes=list_earthquakes_filenames)
                new_results.append(ResultObjects('grid', 'shs',
                                                 {'tws': tws, 'tws_std': tws_std},
                                                 filter_name=r.filter_name,
                                                 domain='all'))

    # Prepare OBP
    if 'ocean' in config_dict["optional_settings"]["domain"]:
        list_earthquakes_filenames = get_eq_filenames(config_dict["optional_settings"])

        for r in results:
            if r.filter_name == 'nofilt':
                continue
            sle, sle_std, residual_obp, residual_obp_std = (
                obp_processing(r.value,
                               file_land_ocean_mask=config_dict["optional_settings"]["land_ocean_mask"],
                               love_numbers=load_love_numbers,
                               list_earthquakes=list_earthquakes_filenames))
            new_results.append(ResultObjects('grid', 'shs',
                                             {'sle': sle, 'sle_std': sle_std,
                                              'residual_obp': residual_obp, 'residual_obp_std': residual_obp_std},
                                             filter_name=r.filter_name,
                                             domain='ocean'))

    # Prepare IM
    logger.info("IM calculation")
    if any(domain in ice
           for domain in config_dict["optional_settings"]["domain"]
           for ice in ["ice", "greenland", "antarctica"]):
        result_nofilt = [r for r in results if r.filter_name == "nofilt"][0]
        load_love = read_load_love_numbers(file_name=config_dict["optional_settings"]["love_numbers"])
        if any(domain in ice
               for domain in config_dict["optional_settings"]["domain"]
               for ice in ["ice", "greenland"]):
            im, im_std = im_processing(
                shc=result_nofilt.value,
                file_name_sensitivity_kernel=config_dict["optional_settings"]["sensitivity_kernel_greenland"],
                love_numbers=load_love,
                logger=logger)
            new_results.append(ResultObjects('grid', 'shs',
                                             {'im': im, 'im_std': im_std},
                                             filter_name='nofilt',
                                             domain='greenland'))
        if any(domain in ice
               for domain in config_dict["optional_settings"]["domain"]
               for ice in ["ice", "antarctica"]):
            im, im_std = im_processing(
                shc=result_nofilt.value,
                file_name_sensitivity_kernel=config_dict["optional_settings"]["sensitivity_kernel_antarctica"],
                love_numbers=load_love,
                logger=logger)
            new_results.append(ResultObjects('grid', 'shs',
                                             {'im': im, 'im_std': im_std},
                                             filter_name='nofilt',
                                             domain='antarctica'))

    from os_l3_publication.io.readers import read_region_geojson
    from os_l3_publication.processing.l4_processing.l4_timeseries import (
        precompute_region_masks, compute_latitudinal_mean_timeseries,
        compute_tws_obp_std
    )

    # --- Regional time series computation ---
    # Read region geometries (e.g., basins or polygons) from GeoJSON
    region_file = config_dict["optional_settings"].get("region_geojson")
    if region_file is not None:
        regions = read_region_geojson(region_file)
        # Compute masks once (to avoid recomputation)
        print("Precomputing region masks...")
        region_masks = precompute_region_masks(grid=results[0].value, regions=regions)
        # Compute regional mean and std time series using precomputed masks
        print("Computing regional mean and std time series...")
        mean_ts = compute_latitudinal_mean_timeseries(
            grid=results[0].value,
            regions=regions,
            precomputed_masks=region_masks,
        )
        std_ts = compute_tws_obp_std(
            grid=results[0].value,
            regions=regions,
            precomputed_masks=region_masks,
        )
        new_results.append(ResultObjects('timeseries', 'regional_means', mean_ts))
        new_results.append(ResultObjects('timeseries', 'regional_stds', std_ts))
