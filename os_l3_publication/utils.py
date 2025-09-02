# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Utils module."""


import logging
import sys
from typing import Dict

import numpy as np

from os_l3_publication.global_constants import constants


def get_constant(name: str):
    """
    Return the value of a global constant by name.

    Parameters:
        name (str): The name of the constant.

    Returns:
        The value of the constant if it exists, otherwise raises AttributeError.
    """
    if hasattr(constants, name):
        return getattr(constants, name)
    else:
        raise AttributeError(f"Constant '{name}' not found.")


def print_constant(name: str):
    """Print the global constants."""
    if hasattr(constants, name):
        value = getattr(constants, name)
        print(f"{name} = {value}")
    else:
        print(f"constant '{name}' not found.")


def create_logger(config_dict: Dict) -> logging.Logger:
    """
    Create and configure a logger based on the provided configuration.

    Parameters:
        config_dict (dict): Dictionary containing pipeline configurations.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logging_dir = config_dict["default_settings"]["output_folder"]
    logging_level = logging.getLevelName(config_dict["optional_settings"]["logging_level"])

    log_formatter = logging.Formatter("[%(levelname)-5.5s]  %(message)s")
    logger = logging.getLogger(__name__)
    logger.handlers.clear()  # Avoid duplicate logs if this is called multiple times

    file_handler = logging.FileHandler(f"{logging_dir}/os_l3_logfile.log", mode="w")
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)

    logger.setLevel(logging_level)

    return logger


def ellipsoid_radius(lat: float) -> float:
    """
    Compute distance to the center of the ellipsoid for a given geocentric latitude.

    Parameters
    ----------
    lat : float
        Geocentric latitude [radians].

    Returns
    -------
    r : float
        Distance from ellipsoid center [m]
    """
    a = get_constant("earths_radius_iers")        # semi-major axis
    f = get_constant("earths_flattening_iers")        # flattening
    b = a * (1 - f)                 # semi-minor axis

    cos_lat = np.cos(lat)
    sin_lat = np.sin(lat)

    r = (a * b) / np.sqrt((b * cos_lat) ** 2 + (a * sin_lat) ** 2)
    return r
