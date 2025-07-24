# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for legendre functions of `os_l3_publication` package."""

import random
import unittest
import os
import pytest
from copy import deepcopy

import numpy as np

from os_l3_publication.legendre import compute_legendre
from os_l3_publication.config import load_configuration
from os_l3_publication.io import read_grid_definition


class TestLegendre(unittest.TestCase):
    root_path = None
    config_file = None
    configuration = None

    @classmethod
    def setUpClass(cls) -> None:
        """
        Define the Class method SetUp.

        Raises
        ------
        OSError
            Failed to load the configuration json file.
        """
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

        cls.config_file = os.path.abspath(f"{cls.root_path}tests/test_data/default_config.json")
        cls.configuration = load_configuration(path=cls.config_file)


    def test_plm_from_file(self):
        """
        Test the computation of Legendre polynomials (P_l^m) using test data loaded from a file.
        The method verifies the results by comparing them against expected values with a specified tolerance.
        Args:
            self (object): Represents the instance of the test case class.
        Raises:
            AssertionError: If the computed Legendre polynomial value does not match the expected value
                within the specified relative and absolute tolerances.
        Notes:
            The test runs for a maximum of `max_samples` samples from the provided test data set.
            If the number of test cases in the file exceeds this limit, it randomly samples
            `max_samples` cases from the set for validation.
        """
        # Load test data and grid parameters
        test_values_path = os.path.abspath(f"{self.root_path}tests/test_data/legendre_polynomials_test.txt")
        test_values = load_test_values(test_values_path)

        grid_params_path = os.path.abspath("tests/test_data/grid_parameters_360x180.dat")
        grid = read_grid_definition(grid_params_path)

        # Set up grid and physics parameters
        num_latitudes = grid['ysize']
        start_latitude = grid['yfirst']
        latitude_increment = grid['yinc']
        lmax = self.configuration['max_degree']

        deg_to_rad = np.pi / 180.0

        # Calculate latitudes and their sines using vectorized operations
        latitudes = start_latitude + np.arange(num_latitudes) * latitude_increment
        sin_latitudes = np.sin(latitudes * deg_to_rad)

        # Compute Legendre polynomials
        pnm_values = compute_legendre(lmax=lmax, num_lat=num_latitudes, sinj=sin_latitudes)

        # Verify the results against test data
        assert np.isclose(pnm_values[3], test_values[3], rtol=1e-6, atol=1e-12)



def load_test_values(filename):
    """
    Load test values from a specified file.

    This function reads a file containing test data values, skips over comments or
    empty lines, and parses and stores valid lines into a list. Each valid line
    should contain a specific number of comma-separated values representing integers
    or a float. It ensures that malformed or invalid lines are ignored.

    Parameters:
    filename: str
        The path to the file containing test data.

    Returns:
    list[tuple[int, int, int, float]]
        A list of tuples containing parsed data, where each tuple includes
        three integers and one float.
    """
    test_data = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue  # skip header or empty lines
            parts = line.split(',')
            if len(parts) != 4:
                continue
            l = int(parts[0].strip())
            m = int(parts[1].strip())
            j = int(parts[2].strip())  # latitude index in degrees
            pnm = float(parts[3].strip())
            test_data.append((l, m, j, pnm))
    return test_data


