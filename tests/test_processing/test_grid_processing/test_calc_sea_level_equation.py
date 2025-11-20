#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for the calculation of the sea level equation in `geogravL3` package."""
import copy
import os
import datetime as dt
import pytest

import numpy as np

from geogravl3.config import load_configuration
from geogravl3.datamodels.grids import Grid3DObject
from geogravl3.io.readers import read_load_love_numbers, read_mask, read_nc
from geogravl3.utils.utils import create_test_logger
from geogravl3.processing.grid_processing.calc_sea_level_equation import calc_sle, \
    _init_rotational_correction
from tests import path_testdata


class TestCalcSLE:
    """Tests for `calc_sea_level_equation` part of the package."""

    root_path = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestCalcSLE class")
        cls.root_path = "../../"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../../../"
        cls.logger = create_test_logger()
        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_configuration(path_config=cls.config_file)

        # Set up resources before tests.
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = read_load_love_numbers(cls.logger, file_name=lovefile)
        lo_file = str(cls.configuration["optional_settings"]["land_ocean_mask"])
        cls.sample_lo_mask = read_mask(cls.logger, file_name=lo_file)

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

    def test_calc_sle_trival(self):
        ocean_mask = copy.copy(self.sample_lo_mask)
        grid_sle_input = Grid3DObject(logger=self.logger,
                                      grid=np.zeros((2, 180, 360)),
                                      dates=np.array([dt.date(2010, 1, 15), dt.date(2010, 2, 15)]),
                                      lon=np.arange(0.5, 360, 1),
                                      lat=np.arange(89.5, -90, -1))

        grid_sle = calc_sle(logger=self.logger,
                            ewh_grid=grid_sle_input,
                            n_iterations=0,
                            n_max=180,
                            love_numbers=self.sample_love_numbers,
                            rotational_feedback=False,
                            only_ocean=False,
                            lo_mask=ocean_mask)
        assert np.allclose(grid_sle.grid, np.zeros((2, 180, 360)))

        grid_sle_input = Grid3DObject(logger=self.logger,
                                      grid=np.ones((2, 180, 360)),
                                      dates=np.array([dt.date(2010, 1, 15), dt.date(2010, 2, 15)]),
                                      lon=np.arange(0.5, 360, 1),
                                      lat=np.arange(89.5, -90, -1))

        grid_sle = calc_sle(logger=self.logger,
                            ewh_grid=grid_sle_input,
                            n_iterations=0,
                            n_max=180,
                            love_numbers=self.sample_love_numbers,
                            rotational_feedback=False,
                            only_ocean=False,
                            lo_mask=ocean_mask)
        assert grid_sle.grid[0, 90, 180] == 0

        grid_sle = calc_sle(logger=self.logger,
                            ewh_grid=grid_sle_input,
                            n_iterations=1,
                            n_max=180,
                            love_numbers=self.sample_love_numbers,
                            rotational_feedback=False,
                            only_ocean=False,
                            lo_mask=ocean_mask)
        assert grid_sle.grid[0, 90, 180] != 0

    def test_errors(self):
        input_data = read_nc(os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia_spherical.nc"))
        grid_sle_input = Grid3DObject(logger=self.logger,
                                      grid=input_data['GRACE_WTH']['value'],
                                      dates=np.array([dt.date(2010, 1, 15)]),
                                      lon=input_data['lon']['value'],
                                      lat=input_data['lat']['value'])
        ocean_mask = copy.copy(self.sample_lo_mask)

        with pytest.raises(ValueError):
            calc_sle(logger=self.logger,
                     ewh_grid=grid_sle_input, n_iterations=-1,
                     n_max=60,
                     love_numbers=self.sample_love_numbers,
                     rotational_feedback=True,
                     lo_mask=ocean_mask)
        with pytest.raises(ValueError):
            calc_sle(logger=self.logger,
                     ewh_grid=grid_sle_input, n_iterations=2,
                     n_max=-2,
                     love_numbers=self.sample_love_numbers,
                     rotational_feedback=True,
                     lo_mask=ocean_mask)

    def test_rotational_feedback(self):
        k_love = self.sample_love_numbers['k']
        corr_cnm, corr_snm = _init_rotational_correction(True, 60, k_love)
        factor = 0.721400857548791  # Value from Fortran code
        assert np.allclose(corr_cnm[2, 1], factor)
        assert np.allclose(corr_snm[2, 1], factor)
        assert corr_cnm[10, 36] == 0
        assert corr_snm[10, 36] == 0
