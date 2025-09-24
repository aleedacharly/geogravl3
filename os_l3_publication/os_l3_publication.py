# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Main module."""

import json
import os
from json import JSONDecodeError
import re
from typing import Dict, Union

import numpy as np
import datetime as dt

from os_l3_publication.config import Config, path_testdata
from os_l3_publication.grid_objects import Grid3DObject
# from os_l3_publication.utils import create_logger
from os_l3_publication.io import read_folder_gfc, read_grid_definition, read_mask, SHObject
from os_l3_publication.xlm_config import load_xml_configuration


class PipelineResults:
    """
    Define a dictionary to store all intermediate results.

    Dictionary is divided into results in the spherical harmonic domain 'shc' and in the spatial domain 'grid'.
    This handles non-mandatory processing steps
    """

    def __init__(self):
        """
        Initialize a PipelineResults instance.

        Attributes:
            data (dict): with two nested dicts, "shc" and "grid"
            current_key (dict): storing for each category ('shc' and 'grid') the latest added results
        """
        self.data = {
            "shc": {},
            "grid": {},
        }
        self.current_key = {
            "shc": None,
            "grid": None,
        }

    def add(self, category: str, key: str, value: Union[list[SHObject], Grid3DObject, dict]):
        """
        Add results to the result dictionary.

        Parameters
        ----------
        category (str): Category in which the results fall, either 'shc' or 'grid'
        key (str): Specific key related to the processing step, should be self-explanatory
        value (list[SHObject], Grid3DObject): Result to be stored, for 'shc' list of SHObjects or dictionary storing
        different filter results, again as a list of SHObjects, for 'grid' Grid3DObject
        """
        if category not in self.data:
            raise ValueError(f"Unknown category '{category}', must be 'shc' or 'grid'")
        self.data[category][key] = value
        self.current_key[category] = key  # update pointer

    def current(self, category: str):
        """
        Return the latest processing result in a given category.

        Parameters
        ----------
        category (str): Either 'shc' or 'grid'
        """
        key = self.current_key[category]
        if key is None:
            raise RuntimeError(f"No results yet for {category}")
        return self.data[category][key]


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

    # Define a dictionary to store all intermediate results, divided into results in the spherical harmonic domain 'shc'
    # and in the spatial domain 'grid'.
    result_dict = PipelineResults()

    # read input files into a list of SH coefficient Objects
    input_shc = read_folder_gfc(config_dict["default_settings"]["input_folder"],
                                config_dict["optional_settings"]["max_degree"])
    result_dict.add('shc', 'input_data', input_shc)

    # Reduce mean field, tbd Issue #22

    # filtering with all filters provided in the config file
    if config_dict["optional_settings"]["filter"] is not None:
        result_filter = {}
        for filter in config_dict["optional_settings"]["filter"]:
            if 'DDK' in filter:
                print(f"Apply the {filter} filter")
                filtered_shc = [SHObject(dt.date(2020, 1, 1), np.ones(3), np.ones(3))]  # dummy result
                # filtered_shc = apply_ddk_filter(result_dict['shc']['unfiltered'], filter)
            elif 'Gauss' in filter:
                filter_width = int(re.fullmatch(r"(Gauss)(\d+)", filter).groups()[1])
                print(f"Apply the Gaussian filter with filter width of {filter_width} km")
                filtered_shc = [SHObject(dt.date(2020, 1, 1), np.ones(3), np.ones(3))]  # dummy result
                # filtered_shc = apply_gauss_filter(result_dict['shc']['unfiltered'], filter_width)
            elif 'VDK' in filter:
                print(f"Apply the {filter} filter")
                filtered_shc = [SHObject(dt.date(2020, 1, 1), np.ones(3), np.ones(3))]  # dummy result
            result_filter[filter] = filtered_shc

    # replacement of c20
    # tbd

    # substract GIA model
    # tbd

    # insert coefficients of geocentre motion

    # substract aliasing signal 161d period

    # SH synthesis

    # Prepare TWS

    # Save TWS

    # Prepare OBP

    # Save OBP

    # Prepare IM

    # Save IM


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


def main(prog_name="GRACE_L3", filename_config=os.path.join(path_testdata, "default_config.json")) -> int:
    """
    Start the pipeline.

    Parameters
    ----------
    prog_name : str
        Program name.

    Returns
    -------
    int : Successful or not the execution.

    Raises
    ------
    OSError
        Failed to load the configuration JSON file.
    SystemExit
        If the GRACE_L3 main process fails to run.
    """
    try:
        # check the current directory
        print(f"GRACE_L3 Directory: {os.getcwd()}")

        root_path = os.getcwd()
        config_file_path = os.path.abspath(os.path.join(root_path, filename_config))

        if filename_config.endswith(".json"):
            try:
                with open(config_file_path) as config_fp:
                    config_dict = json.load(config_fp)
                    config = Config(**config_dict).model_dump(by_alias=True)
            except JSONDecodeError as e:
                raise OSError(f"Failed to load the configuration json file => {e}") from e
        elif filename_config.endswith(".xml"):
            try:
                with open(config_file_path) as config_fp:
                    config = load_xml_configuration(config_file_path)
            except Exception as e:
                raise OSError(f"Failed to load the configuration xml file => {e}") from e
        else:
            raise ValueError(f"Config file {filename_config} is neither a json nor an xml file.")

        run_pipeline(config_dict=config)
    except Exception as e:
        raise SystemExit(f"Exit in {prog_name} function\n{e}") from e

    print(f"{prog_name} succeeded.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    config_file = os.path.join(path_testdata, "default_config.json")
    main(prog_name="GRACE_L3", filename_config=config_file)
