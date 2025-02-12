#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Console script for os_l3_publication."""

import json
import os
import sys
from argparse import ArgumentParser
from json import JSONDecodeError

from os_l3_publication.config import Config

from os_l3_publication.os_l3_publication import start_pipeline


def get_argparser() -> ArgumentParser:
    """
    Creates and configures an argument parser for the program.

    Returns:
        ArgumentParser: A parser configured to handle command-line arguments for the program.

    The parser supports the following arguments:
        - `--filepath` or `-f`: (Required) Specifies the path to the `config.json` file.

    Argument Details:
        - `prog`: The name of the program (`os_l3_publication`).
        - `usage`: Describes the expected command-line usage pattern.
        - `epilog`: Additional information displayed after the help message.

    Example:
        ```
        python script_name.py -f /path/to/config.json
        ```

    Raises:
        SystemExit: If required arguments are missing or invalid when parsing inputs.
    """
    parser = ArgumentParser(
        prog="os_l3_publication",
        usage="os_l3_publication [-h] --filepath FILEPATH",
        epilog="Python package for L3 publication.",
    )

    parser.add_argument(
        "-f", "--filepath", type=str, required=True, help="Path to the config.json file", metavar="FILE"
    )

    return parser


def main(prog_name="os_l3_publication"):
    """
    Main function to parse arguments, load a configuration file, and start a pipeline.

    Args:
        prog_name (str): Name of the program (default is "os_l3_publication").

    The function performs the following tasks:
    1. Parses command-line arguments to retrieve the configuration file path.
    2. Resolves the root directory based on the current working directory.
    3. Loads and validates the JSON configuration file.
    4. Initializes and processes the pipeline using the configuration data.

    Raises:
        OSError: If the JSON configuration file cannot be loaded or is invalid.
        JSONDecodeError: If the JSON configuration file contains syntax errors.

    Side Effects:
        - Changes the current working directory if the script is run from the "test" directory.
        - Prints a success message upon successful execution.

    Example:
        Run the program with a specific configuration file path:
        ```
        python script_name.py --filepath /path/to/config.json
        ```
    """
    parser = get_argparser()
    args = parser.parse_args()
    fp = args.filepath

    root_path = "../"
    if os.path.basename(os.getcwd()) == "test":
        root_path = "/"

    config_file_path = os.path.abspath(os.path.join(root_path, fp))

    try:
        with open(config_file_path) as config_fp:
            config_dict = json.load(config_fp)
            os.chdir("../")
            config = Config(**config_dict).model_dump(by_alias=True)

    except JSONDecodeError as e:
        raise OSError(f"Failed to load the configuration json file => {e}") from e

    start_pipeline(config_dict=config)
    print(f"{prog_name} succeeded.")


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
