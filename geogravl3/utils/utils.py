# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Utils module."""

import logging
import os
import sys
from typing import Dict
import numpy as np

from ..processing.global_constants import constants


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

    os.makedirs(logging_dir, exist_ok=True)
    file_handler = logging.FileHandler(f"{logging_dir}/geogravl3_logfile.log", mode="w")
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)

    logger.setLevel(logging_level)

    return logger


def create_test_logger() -> logging.Logger:
    """
    Create and configure a logger.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logging_level = logging.getLevelName("DEBUG")

    log_formatter = logging.Formatter("[%(levelname)-5.5s]  %(message)s")
    logger = logging.getLogger(__name__)
    logger.handlers.clear()  # Avoid duplicate logs if this is called multiple times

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
    radius = get_constant("earths_radius_iers")
    flattening = get_constant("earths_flattening_iers")

    a = radius * np.cos(lat)
    b = (radius - radius * flattening) * np.sin(lat)

    r = np.sqrt(a ** 2 + b ** 2)

    return r


def normal_gravity(lat: float, height_above_geoid: float) -> float:
    """
    Compute normal gravity in the exterior space.

    Parameters
    ----------
    lat : float
        Geocentric latitude [radians].
    height_above_geoid: float
        Height above the geoid in m
    Returns
    -------
    g_norm : float
        normal gravity dependent on latitude and height [m]
    """
    # Normal gravity at equator and pole
    g_equator = get_constant('standard_gravity_acceleration_equator')
    g_pole = get_constant('standard_gravity_acceleration_pole')

    # 1. Gravity flattening
    beta = (g_pole - g_equator) / g_equator

    # 2. Normal gravity on the ellipsoid
    g_norm_ellip = g_equator * (1.0 + beta * (np.sin(lat) ** 2))

    # 3. Ratio of centrifugal acceleration to normal gravity at equator
    rotation_rate = get_constant('earths_rotation_rate_grs80')
    radius_earth = get_constant('earths_radius_iers')
    m = (rotation_rate ** 2 * radius_earth) / g_equator

    # 4. Taylor series expansion
    deriv1 = -2.0 * g_norm_ellip / radius_earth * (
        1.0 + radius_earth + m - 2.0 * radius_earth * (np.cos(lat) ** 2))
    deriv2 = 6.0 * g_norm_ellip / (radius_earth ** 2)

    # 5. Normal gravity in exterior space
    g_norm = g_norm_ellip + deriv1 * height_above_geoid + deriv2 * height_above_geoid  # <-- Fortran has "+ deriv2*h"
    return g_norm
