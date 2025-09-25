#!/usr/bin/env python
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Console script for os_l3_publication."""


import argparse
from argparse import ArgumentParser, Namespace, ArgumentDefaultsHelpFormatter
import sys
import os
import json
from json.decoder import JSONDecodeError

from os_l3_publication import __version__
from os_l3_publication.config import Config, path_testdata
from os_l3_publication.xml_config import load_xml_configuration
from os_l3_publication.pipeline import run_pipeline

default_config_file = os.path.join(path_testdata, "default_config.json")


def main(filename_config=default_config_file) -> int:
    """
    Start the pipeline.

    Parameters
    ----------
    filename_config : str
        Path to the configuration file.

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
        raise SystemExit(f"Exit in GRACE_L3 function\n{e}") from e

    print(f"GRACE_L3 succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
