# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for sh synthesis function of `os_l3_publication` package."""
import os

import numpy as np
from os_l3_publication.config.json_config import load_json_configuration
from os_l3_publication.datamodels.grids import Grid3DObject
from os_l3_publication.io.readers import read_grid_definition, \
    read_load_love_numbers, read_shnc_coeff_2_SHObject, read_nc
from os_l3_publication.processing.spherical_harmonics.sh_synthesis import sh_synthesis
from os_l3_publication.utils.date_utils import datetime_from_nc_time
from os_l3_publication.utils.utils import create_test_logger
from ... import path_testdata


class TestShSynthesis:
    """Tests for `sh_synthesis` function."""

    config_file = None
    configuration = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestShSynthesis class")
        cls.logger = create_test_logger()

        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_json_configuration(path=cls.config_file)

        # Set up resources before tests.
        file_name = os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia.sh.nc")
        gridfile = str(cls.configuration["optional_settings"]["grid"])
        cls.sample_gridinfo = read_grid_definition(file_name=gridfile)
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = read_load_love_numbers(file_name=lovefile)
        cls.spherical_surface = cls.configuration["optional_settings"]["reference_surface"]
        cls.shc = read_shnc_coeff_2_SHObject(logger=cls.logger, filename=file_name, variable_name='SHM')
        cls.n_max = cls.shc[0].get_max_degree()

        # reference data
        # ellipsoidal
        ref_file_ell = str(os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia_ellipsoidal.nc"))
        ref_ell = read_nc(file_name=ref_file_ell)
        time = datetime_from_nc_time(logger=cls.logger,
                                     time_values=ref_ell["time"]["value"],
                                     time_attributes=ref_ell["time"]["attributes"])
        cls.ref_grid_ell = Grid3DObject(dates=time, grid=ref_ell["GRACE_WTH"]["value"], lat=ref_ell["lat"]["value"],
                                        lon=ref_ell["lon"]["value"])
        # spherical
        ref_file_sph = os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia_spherical.nc")
        ref_sph = read_nc(file_name=ref_file_sph)
        time = datetime_from_nc_time(logger=cls.logger,
                                     time_values=ref_sph["time"]["value"],
                                     time_attributes=ref_sph["time"]["attributes"])
        cls.ref_grid_sph = Grid3DObject(dates=time, grid=ref_sph["GRACE_WTH"]["value"], lat=ref_sph["lat"]["value"],
                                        lon=ref_sph["lon"]["value"])

        # ----------------------------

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

    def test_sh_synthesis_valid_outputs_ellipsoidal(self):
        """Test valid output dimensions of the sh_synthesis function."""
        global_grid = sh_synthesis(
            logger=self.logger,
            shc=self.shc,
            gridinfo=self.sample_gridinfo,
            love_numbers=self.sample_love_numbers,
            n_max=self.n_max,
            ref_surface="ellipsoidal"
        )
        # Check that the result is a Grid3DObject
        assert isinstance(global_grid, Grid3DObject)
        # Check the output dimensions
        assert global_grid.shape == (len(self.shc), int(self.sample_gridinfo["ysize"]),
                                     int(self.sample_gridinfo["xsize"]))
        # Check against reference dates
        np.testing.assert_array_equal(global_grid.dates, self.ref_grid_ell.dates)
        # Check against reference lat/lon
        np.testing.assert_array_equal(global_grid.lat, self.ref_grid_ell.lat)
        np.testing.assert_array_equal(global_grid.lon, self.ref_grid_ell.lon)
        # Check against reference grid values
        np.testing.assert_array_almost_equal(global_grid.grid, self.ref_grid_ell.grid, decimal=10)

    def test_sh_synthesis_valid_outputs_spherical(self):
        """Test valid output dimensions of the sh_synthesis function."""
        global_grid = sh_synthesis(
            logger=self.logger,
            shc=self.shc,
            gridinfo=self.sample_gridinfo,
            love_numbers=self.sample_love_numbers,
            n_max=self.n_max,
            ref_surface="spherical"
        )
        # Check that the result is a Grid3DObject
        assert isinstance(global_grid, Grid3DObject)
        # Check the output dimensions
        assert global_grid.shape == (len(self.shc), int(self.sample_gridinfo["ysize"]),
                                     int(self.sample_gridinfo["xsize"]))
        # Check against reference dates
        np.testing.assert_array_equal(global_grid.dates, self.ref_grid_sph.dates)
        # Check against reference lat/lon
        np.testing.assert_array_equal(global_grid.lat, self.ref_grid_sph.lat)
        np.testing.assert_array_equal(global_grid.lon, self.ref_grid_sph.lon)
        # Check against reference grid values
        np.testing.assert_array_almost_equal(global_grid.grid, self.ref_grid_sph.grid, decimal=10)

    def test_sh_synthesis_no_n_max(self):
        """Test valid output dimensions of the sh_synthesis function."""
        global_grid = sh_synthesis(
            logger=self.logger,
            shc=self.shc,
            gridinfo=self.sample_gridinfo,
            love_numbers=self.sample_love_numbers,
            n_max=None,
            ref_surface="spherical"
        )
        # Check that the result is a Grid3DObject
        assert isinstance(global_grid, Grid3DObject)
        # Check the output dimensions
        assert global_grid.shape == (len(self.shc), int(self.sample_gridinfo["ysize"]),
                                     int(self.sample_gridinfo["xsize"]))
        # Check against reference dates
        np.testing.assert_array_equal(global_grid.dates, self.ref_grid_sph.dates)
        # Check against reference lat/lon
        np.testing.assert_array_equal(global_grid.lat, self.ref_grid_sph.lat)
        np.testing.assert_array_equal(global_grid.lon, self.ref_grid_sph.lon)
        # Check against reference grid values
        np.testing.assert_array_almost_equal(global_grid.grid, self.ref_grid_sph.grid, decimal=6)
