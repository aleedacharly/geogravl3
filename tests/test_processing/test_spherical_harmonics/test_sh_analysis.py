# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for sh analysis function of `geogravL3` package."""
import copy
import os

import numpy as np
import datetime as dt

import pytest

from geogravl3.processing.spherical_harmonics.sh_synthesis import sh_synthesis
from geogravl3.config import load_configuration
from geogravl3.datamodels.grids import Grid3DObject
from geogravl3.io.readers import (read_load_love_numbers, read_shnc_coeff_2_SHObject,
                                  read_grid_definition, read_nc)
from geogravl3.processing.spherical_harmonics.sh_analysis import sh_analysis
from geogravl3.utils.utils import create_test_logger
from geogravl3.utils.date_utils import datetime_from_nc_time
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
        gridfile = str(cls.configuration["optional_settings"]["grid"])
        cls.sample_gridinfo = read_grid_definition(file_name=gridfile)
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = read_load_love_numbers(logger=cls.logger, file_name=lovefile)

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
        file_name = os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia.sh.nc")
        shc = read_shnc_coeff_2_SHObject(logger=self.logger, filename=file_name, variable_name='SHM')
        n_max = shc[0].get_max_degree()
        grid = sh_synthesis(logger=self.logger,
                            shc=shc,
                            gridinfo=self.sample_gridinfo,
                            love_numbers=self.sample_love_numbers,
                            n_max=n_max,
                            ref_surface="spherical")
        sh_object = sh_analysis(logger=self.logger, grid=grid, love_numbers=self.sample_love_numbers, n_max=n_max)

        assert all(
            np.allclose(sh.cnm, ref.cnm[:n_max+1, :n_max+1], rtol=1e-8, atol=1e-13)
            for sh, ref in zip(sh_object, shc)
        )
        assert all(
            np.allclose(sh.snm, ref.snm[:n_max+1, :n_max+1], rtol=1e-8, atol=1e-13)
            for sh, ref in zip(sh_object, shc)
        )

    def test_sh_analysis(self):
        data = np.random.rand(3, 180, 360) * 100
        lon = np.arange(0.5, 360)
        lat = np.arange(89.5, -90, -1)
        dates = np.array([dt.date(2010, i, 15) for i in range(1, 4)])

        grid = Grid3DObject(logger=self.logger, grid=data, dates=dates, lon=lon, lat=lat)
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

        grid = Grid3DObject(logger=self.logger, grid=data, dates=dates, lon=lon, lat=lat)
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

    def test_sh_analysis_against_shnc(self):
        n_max = 90
        file_input = os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia_spherical.nc")
        input_data = read_nc(file_input)
        time = datetime_from_nc_time(logger=self.logger,
                                     time_values=input_data["time"]["value"],
                                     time_attributes=input_data["time"]["attributes"])
        input_grid = Grid3DObject(logger=self.logger,
                                  dates=time[0:2], grid=input_data["GRACE_WTH"]["value"][0:2, :, :],
                                  lat=input_data["lat"]["value"],
                                  lon=input_data["lon"]["value"])

        sh_object = sh_analysis(logger=self.logger, grid=copy.deepcopy(input_grid),
                                love_numbers=self.sample_love_numbers, n_max=n_max)

        file_reference = os.path.join(path_testdata, "processing_testdata", "gsm_sha_spherical.sh.nc")
        sh_reference = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                  filename=file_reference,
                                                  variable_name='SHM')

        assert np.allclose(sh_object[0].cnm, sh_reference[0].cnm[:n_max + 1, :n_max + 1], rtol=1e-8, atol=1e-12)
        assert np.allclose(sh_object[0].snm, sh_reference[0].snm[:n_max+1, :n_max+1], rtol=1e-8, atol=1e-12)
