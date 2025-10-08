#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for the calculation of the sea level equation in `os_l3_publication` package."""
import copy
import os

import numpy as np
import datetime as dt

import pytest

from os_l3_publication.config import load_configuration
from os_l3_publication.grid_objects import Grid2DObject, Grid3DObject
from os_l3_publication.io import read_load_love_numbers, read_mask
from os_l3_publication.utils import get_constant
from os_l3_publication.calc_sea_level_equation import global_weighted_sum, calc_sle, \
    _init_rotational_correction
from . import path_testdata


class TestCalcSLE:
    """Tests for `calc_sea_level_equation` part of the package."""

    root_path = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestCalcSLE class")
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_configuration(path=cls.config_file)

        # Set up resources before tests.
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = read_load_love_numbers(file_name=lovefile)
        lo_file = str(cls.configuration["optional_settings"]["land_ocean_mask"])
        cls.sample_lo_mask = read_mask(lo_file)

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestCalcSLE class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_calc_sle(self):
        grid3D = Grid3DObject(grid=np.ones((2, 180, 360)),
                              dates=np.array([dt.date(2010, m, 15) for m in range(1, 3)]),
                              lon=np.arange(0.5, 360, 1),
                              lat=np.arange(89.5, -90, -1))
        ocean_mask = copy.copy(self.sample_lo_mask)
        ocean_mask.grid = ~ocean_mask.grid
        print('do sle')
        grid_sle = calc_sle(grid3D, n_iterations=2,
                            n_max=60,
                            love_numbers=self.sample_love_numbers,
                            rotational_feedback=True,
                            lo_mask=ocean_mask)
        print(grid_sle.shape)

        with pytest.raises(ValueError):
            calc_sle(grid3D, n_iterations=-1,
                     n_max=60,
                     love_numbers=self.sample_love_numbers,
                     rotational_feedback=True,
                     lo_mask=ocean_mask)
        with pytest.raises(ValueError):
            calc_sle(grid3D, n_iterations=2,
                     n_max=-2,
                     love_numbers=self.sample_love_numbers,
                     rotational_feedback=True,
                     lo_mask=ocean_mask)

    def test_rotational_feedback(self):
        l_love = self.sample_love_numbers['l']
        corr_cnm, corr_snm = _init_rotational_correction(True, 60, l_love)
        factor = (1.0 + l_love[2]) / (0.9667 - 0.2955) * (1.0 + 0.2955 - 0.5984)
        assert corr_cnm[2, 1] == factor
        assert corr_snm[2, 1] == factor
        assert corr_cnm[10, 36] == 0
        assert corr_snm[10, 36] == 0

    def test_global_weighted_sum(self):
        grid2D = Grid2DObject(grid=np.ones((180, 360)),
                              lon=np.arange(0.5, 360, 1),
                              lat=np.arange(89.5, -90, -1))
        global_sum = global_weighted_sum(grid2D)

        global_area = 4 * np.pi * get_constant('earths_radius_iers') ** 2
        assert global_sum == global_area
