#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam


"""Console script for os_l3_publication."""

import argparse
import sys


def get_argparser():
    """Get a console argument parser for os_l3_publication."""
    parser = argparse.ArgumentParser()
    parser.add_argument("_", nargs="*")

    return parser


def main():
    """Console script for os_l3_publication."""
    argparser = get_argparser()
    parsed_args = argparser.parse_args()

    print("Arguments: " + str(parsed_args._))
    print("Replace this message by putting your code into os_l3_publication.os_l3_publication_cli")
    return 0


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
