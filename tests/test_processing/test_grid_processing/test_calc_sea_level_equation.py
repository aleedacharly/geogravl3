#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for the calculation of the sea level equation in `os_l3_publication` package."""
import copy
import os
import sys

import numpy as np
import datetime as dt

import pytest

from os_l3_publication.config import load_configuration
from os_l3_publication.datamodels.grids import Grid2DObject, Grid3DObject
from os_l3_publication.io.readers import read_load_love_numbers, read_mask, read_nc
from os_l3_publication.utils.utils import get_constant
from os_l3_publication.processing.grid_processing.calc_sea_level_equation import global_weighted_sum, calc_sle, \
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

        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_configuration(path_config=cls.config_file)

        # Set up resources before tests.
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = read_load_love_numbers(file_name=lovefile)
        lo_file = "/home/boergens/Dokumente/Programme/def/lwmask/sleocn_aod06_1.0.nc"
        # str(cls.configuration["optional_settings"]["land_ocean_mask"])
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
        import matplotlib.pyplot as plt
        def _plot_grids(grid1, grid2):
            plt.figure()
            plt.subplot(1, 3, 1)
            plt.imshow(grid1, vmin=-0.015, vmax=0.03)
            plt.colorbar(orientation='horizontal')
            plt.title('my processing')
            plt.subplot(1, 3, 2)
            plt.imshow(grid2, vmin=-0.015, vmax=0.03)
            plt.colorbar(orientation='horizontal')
            plt.title('reference')
            plt.subplot(1, 3, 3)
            plt.imshow(grid1 - grid2)
            plt.colorbar(orientation='horizontal')
            plt.title('my processing - reference')
            return None

        input_data = read_nc(os.path.join(path_testdata, "sle_in.nc"))
        grid_sle_input = Grid3DObject(grid=input_data['GRACE_WTH']['value'],
                                      dates=np.array([dt.date(2010, 1, 15), dt.date(2010, 2, 15)]),
                                      lon=input_data['lon']['value'],
                                      lat=input_data['lat']['value'])
        ocean_mask = copy.copy(self.sample_lo_mask)
        # ocean_mask.grid = ~ocean_mask.grid

        # rotational feedback no, only ocean no:
        grid_sle = calc_sle(grid_sle_input, n_iterations=2,
                                                n_max=180,
                                                love_numbers=self.sample_love_numbers,
                                                rotational_feedback=False,
                                                only_ocean=False,
                                                lo_mask=ocean_mask)
        ref_data = read_nc(os.path.join(path_testdata, "sleout.nc"))
        grid_sle_ref = ref_data['SLE']['value']
        _plot_grids(grid_sle.grid[0], grid_sle_ref[0])

        # rotational feedback yes, only ocean yes:
        grid_sle = calc_sle(grid_sle_input, n_iterations=2,
                            n_max=180,
                            love_numbers=self.sample_love_numbers,
                            rotational_feedback=True,
                            only_ocean=True,
                            lo_mask=ocean_mask)
        ref_data = read_nc(os.path.join(path_testdata, "sleout_rotational_feedback_onlyocean.nc"))
        grid_sle_ref = ref_data['SLE']['value']
        _plot_grids(grid_sle.grid[0], grid_sle_ref[0])

        # rotational feedback yes, only ocean no:
        grid_sle = calc_sle(grid_sle_input, n_iterations=2,
                            n_max=180,
                            love_numbers=self.sample_love_numbers,
                            rotational_feedback=True,
                            only_ocean=False,
                            lo_mask=ocean_mask)
        ref_data = read_nc(os.path.join(path_testdata, "sleout_rotational_feedback.nc"))
        grid_sle_ref = ref_data['SLE']['value']
        _plot_grids(grid_sle.grid[0], grid_sle_ref[0])

        # rotational feedback no, only ocean yes:
        grid_sle = calc_sle(grid_sle_input, n_iterations=2,
                            n_max=180,
                            love_numbers=self.sample_love_numbers,
                            rotational_feedback=False,
                            only_ocean=True,
                            lo_mask=ocean_mask)
        ref_data = read_nc(os.path.join(path_testdata, "sleout_onlyocean.nc"))
        grid_sle_ref = ref_data['SLE']['value']
        _plot_grids(grid_sle.grid[0], grid_sle_ref[0])
        plt.show()





        assert np.allclose(grid_sle.grid[0, :, :], grid_sle_ref[0, :, :])

        # grid_sle = calc_sle(grid_sle_input, n_iterations=2,
        #                     n_max=60,
        #                     love_numbers=self.sample_love_numbers,
        #                     rotational_feedback=True,
        #                     lo_mask=ocean_mask)
        # print(grid_sle.shape)

        # with pytest.raises(ValueError):
        #     calc_sle(grid_sle_input, n_iterations=-1,
        #              n_max=60,
        #              love_numbers=self.sample_love_numbers,
        #              rotational_feedback=True,
        #              lo_mask=ocean_mask)
        # with pytest.raises(ValueError):
        #     calc_sle(grid_sle_input, n_iterations=2,
        #              n_max=-2,
        #              love_numbers=self.sample_love_numbers,
        #              rotational_feedback=True,
        #              lo_mask=ocean_mask)

    def test_errors(self):
        input_data = read_nc(os.path.join(path_testdata, "sle_in.nc"))
        grid_sle_input = Grid3DObject(grid=input_data['GRACE_WTH']['value'],
                                      dates=np.array([dt.date(2010, 1, 15), dt.date(2010, 2, 15)]),
                                      lon=input_data['lon']['value'],
                                      lat=input_data['lat']['value'])
        ocean_mask = copy.copy(self.sample_lo_mask)

        with pytest.raises(ValueError):
            calc_sle(grid_sle_input, n_iterations=-1,
                     n_max=60,
                     love_numbers=self.sample_love_numbers,
                     rotational_feedback=True,
                     lo_mask=ocean_mask)
        with pytest.raises(ValueError):
            calc_sle(grid_sle_input, n_iterations=2,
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

    def test_global_weighted_sum(self):
        grid2D = Grid2DObject(grid=np.ones((180, 360)),
                              lon=np.arange(0.5, 360, 1),
                              lat=np.arange(89.5, -90, -1))
        global_sum = global_weighted_sum(grid2D)

        global_area = 4 * np.pi * get_constant('earths_radius_iers') ** 2
        assert global_sum == global_area
