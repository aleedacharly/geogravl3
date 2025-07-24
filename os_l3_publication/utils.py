# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Utils module."""

from .global_constants import constants


def get_constants():
    """Return the constants class so users don't need to import global_constants directly."""
    return constants


def print_constant(name: str):
    """Print the global constants."""
    if hasattr(constants, name):
        value = getattr(constants, name)
        print(f"{name} = {value}")
    else:
        print(f"constant '{name}' not found.")
