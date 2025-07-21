# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Main module."""

import json
import logging
import os
import sys
from json import JSONDecodeError

from os_l3_publication.config import Config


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

        logging_dir = config_dict["default_settings"]["output_folder"]
        logging_level = logging.getLevelName(config_dict["optional_settings"]["logging_level"])

        log_formatter = logging.Formatter("[%(levelname)-5.5s]  %(message)s")
        logger = logging.getLogger(__name__)

        file_handler = logging.FileHandler(f"{logging_dir}/os_l3_logfile.log", mode="w")
        file_handler.setFormatter(log_formatter)
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(log_formatter)
        logger.addHandler(console_handler)
        logger.setLevel(logging_level)

        logger.info(f"Starting os l3 pipeline with the following configuration: {config_dict}")
    except Exception as e:
        raise Exception(f"Failed to start os l3 pipeline => {e}") from e


def main(prog_name="GRACE_L3") -> int:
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

        fp = "tests/test_data/default_config.json"

        config_file_path = os.path.abspath(os.path.join(root_path, fp))

        try:
            with open(config_file_path) as config_fp:
                config_dict = json.load(config_fp)
                config = Config(**config_dict).model_dump(by_alias=True)
        except JSONDecodeError as e:
            raise OSError(f"Failed to load the configuration json file => {e}") from e

        run_pipeline(config_dict=config)
    except Exception as e:
        raise SystemExit(f"Exit in {prog_name} function\n{e}") from e

    print(f"{prog_name} succeeded.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    main(prog_name="GRACE_L3")
