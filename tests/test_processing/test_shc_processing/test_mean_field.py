#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `mean field` in `geogravL3` package."""
import os

import numpy as np

from geogravl3.io.readers import read_shnc_coeff_2_SHObject
from geogravl3.processing.timeseries import remove_mean_sh
from geogravl3.utils.utils import create_test_logger
from ... import path_testdata


class TestRemoveMean:
    """Tests for `remove_mean` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestRemoveMean class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestRemoveMean class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_mean_field(self):
        input_file = os.path.join(path_testdata, 'processing_testdata', 'gsm.sh.nc')
        input_shc = read_shnc_coeff_2_SHObject(logger=self.logger, filename=input_file, variable_name='SHM')
        times = np.array([s.date for s in input_shc])

        ref_file_full = os.path.join(path_testdata, 'processing_testdata', 'gsm_mean_full_reduced_1.sh.nc')
        ref_full_shc = read_shnc_coeff_2_SHObject(logger=self.logger, filename=ref_file_full, variable_name='SHM')
        mean_field_dict_full = remove_mean_sh(logger=self.logger, times=times, sh_list=input_shc.copy())
        mean_field_reduced_shc = mean_field_dict_full['sh_demeaned']
        np.testing.assert_allclose(ref_full_shc[0].cnm, mean_field_reduced_shc[0].cnm, atol=1e-15, rtol=1e-13)
        np.testing.assert_allclose(ref_full_shc[0].snm, mean_field_reduced_shc[0].snm, atol=1e-15, rtol=1e-13)

        mean_field_dict_1_12 = remove_mean_sh(logger=self.logger, times=times, sh_list=input_shc.copy(),
                                              start_idx=0, end_idx=11)

        mean_field_shc = mean_field_dict_1_12['mean_values']
        ref_file_1_12_mean = os.path.join(path_testdata, 'processing_testdata', 'gsm_mean_1_12.sh.nc')
        ref_1_12_mean_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                       filename=ref_file_1_12_mean,
                                                       variable_name='SHM')
        np.testing.assert_allclose(ref_1_12_mean_shc[0].cnm, mean_field_shc.cnm, atol=1e-15, rtol=1e-13)
        np.testing.assert_allclose(ref_1_12_mean_shc[0].snm, mean_field_shc.snm, atol=1e-15, rtol=1e-13)

        ref_file_1_12 = os.path.join(path_testdata, 'processing_testdata', 'gsm_mean_1_12_reduced_1.sh.nc')
        ref_1_12_shc = read_shnc_coeff_2_SHObject(logger=self.logger, filename=ref_file_1_12, variable_name='SHM')
        mean_field_reduced_shc = mean_field_dict_1_12['sh_demeaned']
        np.testing.assert_allclose(ref_1_12_shc[0].cnm, mean_field_reduced_shc[0].cnm, atol=1e-15, rtol=1e-13)
        np.testing.assert_allclose(ref_1_12_shc[0].snm, mean_field_reduced_shc[0].snm, atol=1e-15, rtol=1e-13)
