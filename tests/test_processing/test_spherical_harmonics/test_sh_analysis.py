# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for sh analysis function of `os_l3_publication` package."""
import os

import numpy as np
import datetime as dt

import pytest

from os_l3_publication.processing.spherical_harmonics.sh_synthesis import sh_synthesis
from os_l3_publication.config import load_configuration
from os_l3_publication.datamodels.grids import Grid3DObject
from os_l3_publication.io.readers import read_load_love_numbers, read_shnc_coeff_2_SHObject, read_grid_definition
from os_l3_publication.processing.spherical_harmonics.sh_analysis import sh_analysis
from os_l3_publication.utils.utils import create_test_logger
from ... import path_testdata


class TestShAnalysis:
    """Tests for `sh_synthesis` function."""

    root_path = None
    config_file = None
    configuration = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestShAnalysis class")
        cls.logger = create_test_logger()
        cls.root_path = "../../"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../../../"

        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_configuration(path_config=cls.config_file)

        # Set up resources before tests.
        file_name = os.path.join(path_testdata, "gfz06ml2b_gsm_gauss300.sh.nc")
        gridfile = str(cls.configuration["optional_settings"]["grid"])
        cls.sample_gridinfo = read_grid_definition(file_name=gridfile)
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = read_load_love_numbers(file_name=lovefile)
        cls.spherical_surface = cls.configuration["optional_settings"]["reference_surface"]
        cls.shc = read_shnc_coeff_2_SHObject(filename=file_name, variable_name='SHM')
        cls.n_max = cls.shc[0].get_max_degree()

    @classmethod
    def teardown_class(cls):
        """Clean up resources after tests."""
        pass

    def setup_method(self, method):
        """Set up before each test."""
        pass

    def teardown_method(self, method):
        """Tear down after each test."""
        pass

    def test_sh_analysis_loop(self):
        grid = sh_synthesis(shc=self.shc,
                            gridinfo=self.sample_gridinfo,
                            love_numbers=self.sample_love_numbers,
                            n_max=self.n_max,
                            ref_surface="spherical")

        sh_object = sh_analysis(logger=self.logger, grid=grid, love_numbers=self.sample_love_numbers, n_max=self.n_max)

        assert all(
            np.allclose(sh.cnm, ref.cnm)
            for sh, ref in zip(sh_object, self.shc)
        )
        assert all(
            np.allclose(sh.snm, ref.snm)
            for sh, ref in zip(sh_object, self.shc)
        )

    def test_sh_analysis(self):
        data = np.random.rand(3, 180, 360) * 100
        lon = np.arange(0.5, 360)
        lat = np.arange(89.5, -90, -1)
        dates = np.array([dt.date(2010, i, 15) for i in range(1, 4)])

        grid = Grid3DObject(data, dates, lon, lat)
        sh_object = sh_analysis(logger=self.logger, grid=grid, love_numbers=self.sample_love_numbers, n_max=None)

        # test that all time steps have been processed
        assert len(sh_object) == 3
        # test for correct shape of the shc
        assert all(shc.cnm.shape == (91, 91) for shc in sh_object)
        assert all(shc.snm.shape == (91, 91) for shc in sh_object)

        # test for correct lower triangular matrix
        assert all(np.allclose(shc.cnm, np.tril(shc.cnm)) for shc in sh_object)
        assert all(np.allclose(shc.snm, np.tril(shc.snm)) for shc in sh_object)

        # test that results are not 0
        assert all(np.max(abs(shc.cnm)) > 0 for shc in sh_object)
        assert all(np.max(abs(shc.snm)) > 0 for shc in sh_object)

        # test correct raising of errors
        with pytest.raises(ValueError):
            sh_analysis(logger=self.logger, grid=grid, love_numbers=self.sample_love_numbers, n_max=7.5)
        with pytest.raises(ValueError):
            sh_analysis(logger=self.logger, grid=grid, love_numbers=self.sample_love_numbers, n_max=-1)

    def test_sh_analysis_nonglobal(self):
        data = np.random.rand(3, 90, 180) * 100
        lon = np.arange(0.5, 180)
        lat = np.arange(89.5, 0, -1)
        dates = np.array([dt.date(2010, i, 15) for i in range(1, 4)])

        grid = Grid3DObject(data, dates, lon, lat)
        sh_object = sh_analysis(logger=self.logger, grid=grid, love_numbers=self.sample_love_numbers, n_max=None)

        # test that all time steps have been processed
        assert len(sh_object) == 3
        # test for correct shape of the shc
        assert all(shc.cnm.shape == (91, 91) for shc in sh_object)
        assert all(shc.snm.shape == (91, 91) for shc in sh_object)

        # test for correct lower triangular matrix
        assert all(np.allclose(shc.cnm, np.tril(shc.cnm)) for shc in sh_object)
        assert all(np.allclose(shc.snm, np.tril(shc.snm)) for shc in sh_object)

        # test that results are not 0
        assert all(np.max(abs(shc.cnm)) > 0 for shc in sh_object)
        assert all(np.max(abs(shc.snm)) > 0 for shc in sh_object)
