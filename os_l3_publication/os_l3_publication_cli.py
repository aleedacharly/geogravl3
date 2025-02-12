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

from config import Config

from os_l3_publication import startPipeline


def getArgparser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="os_l3_publication",
        usage="os_l3_publication [-h] --filepath FILEPATH",
        epilog="Python package to ...",  # TODO
    )

    parser.add_argument(
        "-f", "--filepath", type=str, required=True, help="Path to the config.json file", metavar="FILE"
    )

    return parser


def main(prog_name="os_l3_publication"):
    parser = getArgparser()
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

    startPipeline(config_dict=config)
    print(f"{prog_name} succeeded.")


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
