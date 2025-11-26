#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `gia correction` in `geogravL3` package."""
import os

import numpy as np

from geogravl3.processing.shc_processing.gia_correction import get_gia_model, reduce_gia_model
from geogravl3.io.readers import read_shnc_coeff_2_SHObject
from geogravl3.utils.utils import create_test_logger
from ... import path_testdata, path_resources


class TestGiaCorrection:
    """Tests for `gia_correction` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestGiaCorrection class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestGiaCorrection class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_get_gia_model(self):
        """
        Test the function get_gia_model

        filename_gia_trend_reference:
            Path to the reference file
        filename_gia:
            Path to file from which the gia trend shall be computed

        The function tests:
        - Correct dates
        - Correct values of the cnm array.
        - Correct vales of the snm array.
        """
        filename_gia_trend_reference = os.path.join(path_testdata, 'processing_testdata', "gia_trend_1_12.sh.nc")
        gia_trend_ref_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                       filename=filename_gia_trend_reference,
                                                       variable_name='GIA')
        time = [g.date for g in gia_trend_ref_shc]

        filename_gia = os.path.join(path_resources, "gia", "ICE-6G_D-STOKES_GraceApprox.gfc_2000_01_01.gfc")
        gia_trend_shc = get_gia_model(logger=self.logger, filename=filename_gia, max_degree=90, dates=time)

        assert [g.date for g in gia_trend_shc] == [g.date for g in gia_trend_ref_shc]
        assert np.allclose(gia_trend_shc[0].cnm, gia_trend_ref_shc[0].cnm, atol=1e-12, rtol=0)
        assert np.allclose(gia_trend_shc[10].cnm, gia_trend_ref_shc[10].cnm, atol=1e-12, rtol=0)
        assert np.allclose(gia_trend_shc[-1].cnm, gia_trend_ref_shc[-1].cnm, atol=1e-12, rtol=0)

        assert np.allclose(gia_trend_shc[0].snm, gia_trend_ref_shc[0].snm, atol=1e-12, rtol=0)
        assert np.allclose(gia_trend_shc[10].snm, gia_trend_ref_shc[10].snm, atol=1e-12, rtol=0)
        assert np.allclose(gia_trend_shc[-1].snm, gia_trend_ref_shc[-1].snm, atol=1e-12, rtol=0)

    def test_reduce_gia_model(self):
        """
        Test the function reduce_gia_model

        filename_shc:
            Path to the reference input file
        filename_gia:
            Path to file from which the gia trend shall be computed
        filename_gia_reduced_shc:
            Path to reference output file

        The function tests:
        - Correct values of the cnm array.
        - Correct vales of the snm array.
        """
        filename_gia = os.path.join(path_resources, "gia", "ICE-6G_D-STOKES_GraceApprox.gfc_2000_01_01.gfc")
        filename_shc = os.path.join(path_testdata, 'processing_testdata', "gsm_ddk3.sh.nc")
        input_ref_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                   filename=filename_shc,
                                                   variable_name='SHM')
        output = reduce_gia_model(logger=self.logger, filename_gia_model=filename_gia, shc=input_ref_shc)

        filename_gia_reduced_shc = os.path.join(path_testdata, 'processing_testdata', "gsm_ddk3_gia.sh.nc")
        output_ref_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                    filename=filename_gia_reduced_shc,
                                                    variable_name='SHM')

        assert np.allclose(output[0].cnm, output_ref_shc[0].cnm)

        assert np.allclose(output[0].snm, output_ref_shc[0].snm)
