# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for legendre functions of `os_l3_publication` package."""

import random
import unittest
import os

import numpy as np

from os_l3_publication.legendre import legnorm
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
        # Load test data and grid parameters
        test_values_path = os.path.abspath("tests/test_data/legendre_polynomials_test.txt")
        test_values = load_test_values(test_values_path)

        grid_params_path = os.path.abspath("tests/test_data/grid_parameters_360x180.dat")
        grid = read_grid_definition(grid_params_path)

        # Set up grid and physics parameters
        num_latitudes = grid['ysize']  # 180
        start_latitude = grid['yfirst']  # 89.5
        latitude_increment = grid['yinc']  # -1
        lmax = self.configuration['optional_settings']['max_degree']
        colat = np.arange(1, 180, 1)


        # Compute Legendre polynomials
        m_vec = np.arange(0, lmax + 1).reshape(-1, 1)
        l_vec = np.arange(0, lmax + 1)
        results = {}
        for k in range(len(l_vec)):
            p_func, _ = legnorm(degrees=l_vec[k:], m=k, colat=colat)
            results[k] = p_func

       # print(len(results))   # 97
       # print(len(results[0]))  # 179
       # print(len(results[0][0]))  #97

        #result[0][X][0] is 0, 0, X+1, from legendre_polynomials_test.txt (1.00000000000000)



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


