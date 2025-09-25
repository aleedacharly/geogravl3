import os

import numpy as np

from os_l3_publication.gia_correction import get_gia_model, reduce_gia_model
from os_l3_publication.io import read_shnc_coeff_2_SHObject
from . import path_testdata, path_resources


class TestGiaCorrection:
    """Tests for `gia_correction` part of the package."""

    root_path = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestGiaCorrection class")
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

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
        filename_gia_trend_reference = os.path.join(path_testdata, "gia_trend.sh.nc")
        gia_trend_ref_shc = read_shnc_coeff_2_SHObject(filename_gia_trend_reference, 'GIA')
        time = [g.date for g in gia_trend_ref_shc]

        filename_gia = os.path.join(path_resources, "gia", "ICE-6G_D-STOKES_GraceApprox.gfc_2000_01_01.gfc")
        gia_trend_shc = get_gia_model(filename_gia, 90, time)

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
        filename_shc = os.path.join(path_testdata, "cst06ml2b_gsm_vdk3.sh.nc")
        input_ref_shc = read_shnc_coeff_2_SHObject(filename_shc, 'SHM')
        output = reduce_gia_model(filename_gia, input_ref_shc)

        filename_gia_reduced_shc = os.path.join(path_testdata, "cst06ml2b_gsm_vdk3_gia_removed.sh.nc")
        output_ref_shc = read_shnc_coeff_2_SHObject(filename_gia_reduced_shc, 'SHM')

        assert np.allclose(output[0].cnm, output_ref_shc[0].cnm, atol=1e-12, rtol=0)
        assert np.allclose(output[10].cnm, output_ref_shc[10].cnm, atol=1e-12, rtol=0)
        assert np.allclose(output[-1].cnm, output_ref_shc[-1].cnm, atol=1e-12, rtol=0)

        assert np.allclose(output[0].snm, output_ref_shc[0].snm, atol=1e-12, rtol=0)
        assert np.allclose(output[10].snm, output_ref_shc[10].snm, atol=1e-12, rtol=0)
        assert np.allclose(output[-1].snm, output_ref_shc[-1].snm, atol=1e-12, rtol=0)
