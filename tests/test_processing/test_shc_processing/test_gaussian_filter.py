#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for gaussian filtering in `geogravL3` package."""
import os
import pytest

import numpy as np

from geogravl3.processing.shc_processing.gaussian_filter import filt_gaussian
from geogravl3.io.readers import read_shnc_coeff_2_SHObject
from geogravl3.processing.shc_processing.run_filter import run_gauss_filter
from geogravl3.utils.utils import create_test_logger
from ... import path_testdata

TOL = 10 ** -10


class TestGaussianFilter:
    """Tests for `gaussian_filter` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestGaussianFilter class")
        cls.logger = create_test_logger()
        cls.test_folder = os.path.join(path_testdata, "processing_testdata")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestGaussianFilter class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    @pytest.mark.parametrize("Lmax", [0, 1, 5, 32])
    def test_R_zero_returns_constant(self, Lmax):
        gW = filt_gaussian(Lmax, radius=0.0)
        expected = 1.0 / (2.0 * np.pi)
        assert gW.shape == (Lmax + 1,)
        assert np.allclose(gW, expected, atol=TOL)

    @pytest.mark.parametrize("Lmax,R", [(10, 100), (60, 300), (120, 1000)])
    def test_length_nonneg_finite(self, Lmax, R):
        gW = filt_gaussian(Lmax, R)
        assert gW.shape == (Lmax + 1,)
        assert np.all(np.isfinite(gW))
        assert np.all(gW >= -TOL)

    @pytest.mark.parametrize("Lmax,R", [(120, 300)])
    def test_monotonic_until_zero_then_all_zero(self, Lmax, R):

        def _first_zero_idx(arr, eps=1e-12):
            zeros = np.where(arr <= eps)[0]
            return int(zeros[0]) if zeros.size else len(arr)

        tol = 10 ** -10
        gW = filt_gaussian(Lmax, R)
        k = _first_zero_idx(gW)
        if k > 1:
            diffs = np.diff(gW[:k])
            assert np.all(diffs <= tol)
        if k < len(gW):
            tail = gW[k:]
            assert np.all(tail <= tol)

    def test_stronger_smoothing_means_smaller_high_degree_weights(self):
        Lmax = 60
        a = filt_gaussian(lmax=Lmax, radius=100)
        b = filt_gaussian(lmax=Lmax, radius=1000)
        assert np.isclose(a[0], b[0], atol=TOL)
        assert np.all(b[1:] <= a[1:] + TOL)

    @pytest.mark.parametrize("R", [50, 200, 800])
    def test_no_nan_inf_across_range(self, R):
        gW = filt_gaussian(lmax=100, radius=R)
        assert np.all(np.isfinite(gW))

    def test_filter_coefficients(self):
        """
        Test the computation of Gaussian filter coefficients.

        filename_ref
            Path to the reference results which have to be duplicated

        The function tests:
        - Correct filter coefficients for Gaussian 300km filter
        """
        filename_ref = os.path.join(self.test_folder, "gauss_filter_coeff_300.txt")
        degrees = []
        filter_coefficients = []
        with open(filename_ref) as fid:
            for ln in fid:
                line = ln.split()
                degrees.append(int(line[0]))
                filter_coefficients.append(float(line[1]))
        gW = filt_gaussian(lmax=96, radius=300)
        for i in range(len(gW)):
            assert np.allclose(filter_coefficients[i], gW[i])

    def test_run_gauss_filter(self):
        """
        Test the run_gaussian_filter function.

        filename_input_shc:
            Path to input data
        filename_output_ref_shc:
            Path to the reference results which have to be duplicated

        The function tests:
        - Correct filtering if lmax is None
        - Correct filtering if lmax is 60 (smaller than max degree of input file)
        - Correct filtering if lmax is 120 (larger than max degree of input file)
        - Raising ValueError if filter width is invalid
        """
        filename_input_shc = os.path.join(self.test_folder, "gsm_mean_full_reduced_1.sh.nc")
        input_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                               filename=filename_input_shc,
                                               variable_name='SHM')
        max_deg_input = input_shc[0].get_max_degree()

        filename_output_ref_shc = os.path.join(self.test_folder, "gsm_gauss300.sh.nc")
        output_ref_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                    filename=filename_output_ref_shc,
                                                    variable_name='SHM')

        output_shc = run_gauss_filter(input_shc=input_shc, radius_km=300, lmax=None, logger=self.logger)
        assert np.allclose(output_shc[0].cnm, output_ref_shc[0].cnm)
        assert np.allclose(output_shc[0].snm, output_ref_shc[0].snm)

        output_shc = run_gauss_filter(input_shc=input_shc, radius_km=300, lmax=60, logger=self.logger)
        assert np.allclose(output_shc[0].cnm, output_ref_shc[0].cnm[:61, :61])
        assert np.allclose(output_shc[0].snm, output_ref_shc[0].snm[:61, :61])
        assert output_shc[0].cnm.shape == (61, 61)
        assert output_shc[0].snm.shape == (61, 61)

        output_shc = run_gauss_filter(input_shc=input_shc, radius_km=300, lmax=120, logger=self.logger)
        assert np.allclose(output_shc[0].cnm, output_ref_shc[0].cnm)
        assert np.allclose(output_shc[0].snm, output_ref_shc[0].snm)
        assert output_shc[0].cnm.shape == (max_deg_input + 1, max_deg_input + 1)
        assert output_shc[0].snm.shape == (max_deg_input + 1, max_deg_input + 1)

        filename_output_ref_shc = os.path.join(self.test_folder, "gsm_gauss500.sh.nc")
        output_ref_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                    filename=filename_output_ref_shc,
                                                    variable_name='SHM')

        output_shc = run_gauss_filter(input_shc=input_shc, radius_km=500, lmax=None, logger=self.logger)
        assert np.allclose(output_shc[0].cnm, output_ref_shc[0].cnm)
        assert np.allclose(output_shc[0].snm, output_ref_shc[0].snm)

        with pytest.raises(ValueError):
            run_gauss_filter(input_shc=input_shc, radius_km=-300, lmax=None, logger=self.logger)
