#!/usr/bin/env python
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Console script for os_l3_publication."""


from argparse import ArgumentParser, Namespace
import sys
import os
import json
from json.decoder import JSONDecodeError

from os_l3_publication import __version__
from os_l3_publication.config import Config, path_testdata
from os_l3_publication.xml_config import load_xml_configuration
from os_l3_publication.pipeline import run_pipeline

default_config_file = os.path.join(path_testdata, "default_config.json")


def get_argparser():
    """Get a console argument parser for os_l3_publication."""
    parser = ArgumentParser(
        prog='os_l3_publication',
        description='OS_L3_Publication command line argument parser',
        epilog="use '>>> os_l3_publication -h' for detailed documentation and usage hints."
    )
    parser.add_argument('config_file', type=str,
                        help='Path to the configuration file (JSON or XML format).')
    parser.add_argument('--version', action='version', version=__version__)
    parser.set_defaults(func=get_config_and_run_pipeline)

    return parser


def get_config_and_run_pipeline(path_config: str):
    """
    Start the pipeline.

    Parameters
    ----------
    path_config : str
        Path to the configuration file.

    Returns
    -------
    int : Successful or not the execution.

    Raises
    ------
    OSError
        Failed to load the configuration JSON/XML file.
    ValueError
        Wrong file extension of the configuration file.
    """
    # check the current directory
    print(f"GRACE_L3 Directory: {os.getcwd()}")

    if path_config.endswith(".json"):
        try:
            with open(path_config) as config_fp:
                config_dict = json.load(config_fp)
                config = Config(**config_dict).model_dump(by_alias=True)
        except JSONDecodeError as e:
            raise OSError(f"Failed to load the configuration json file => {e}") from e
    elif path_config.endswith(".xml"):
        try:
            config = load_xml_configuration(path_config)
        except Exception as e:
            raise OSError(f"Failed to load the configuration xml file => {e}") from e
    else:
        raise ValueError(f"Config file {path_config} is neither a json nor an xml file.")

    # run the pipeline (only if not running in CI test mode)
    if os.environ.get('IS_CI_TEST', 'False') != 'True':
        run_pipeline(config_dict=config)


def main(parsed_args: Namespace = None) -> int:
    """Run the argument parser and forward the arguments to the linked functions.

    Parameters
    ----------
    parsed_args : Namespace
        argparse.Namespace instance of already parsed arguments
        (allows to call main() from test_cli_parser.py while passing specific arguments)

    Returns
    -------
    int : exitcode (0: all fine, >=1: failed)

    Raises
    ------
    SystemExit
        If the GRACE_L3 main process fails to run.
    """
    if not parsed_args:
        parsed_args: Namespace = get_argparser().parse_args()

    try:
        parsed_args.func(parsed_args.config_file)

        print("GRACE_L3 succeeded.")
        return 0

    except Exception as e:
        raise SystemExit(f"Exit in GRACE_L3 function\n{e}") from e


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
