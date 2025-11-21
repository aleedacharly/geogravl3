#!/usr/bin/env python
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Console script for geogravL3."""


from argparse import ArgumentParser, Namespace
import sys
import os

from geogravl3 import __version__
from geogravl3.config import load_configuration, path_testdata
from geogravl3.pipeline import run_pipeline
from geogravl3.data_downloads.downloads import download_resources

default_config_file = os.path.join(path_testdata, "default_config.json")


def get_argparser():
    """Get a console argument parser for geogravL3."""
    parser = ArgumentParser(
        prog='geogravL3',
        description='geogravL3 command line argument parser',
        epilog="use '>>> geogravL3 -h' for detailed documentation and usage hints."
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
        Path to the configuration file (JSON or XML format).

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
    print(f"Current Directory: {os.getcwd()}")

    # download resource files if not already downloaded or running within a local repository
    download_resources()

    config = load_configuration(path_config)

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
        If the geogravL3 main process fails to run.
    """
    if not parsed_args:
        parsed_args: Namespace = get_argparser().parse_args()

    parsed_args.func(parsed_args.config_file)

    print("geogravL3 succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
