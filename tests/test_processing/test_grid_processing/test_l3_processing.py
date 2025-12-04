#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `l3_processing` module."""

import os
import datetime as dt
import pytest

import numpy as np

import geogravl3.processing.grid_processing.l3_processing as l3
import geogravl3.io.readers as rd
from geogravl3.config import load_configuration
from geogravl3.datamodels.grids import Grid3DObject
from geogravl3.datamodels.shc import SHObject
from geogravl3.utils.utils import create_test_logger, get_constant
from geogravl3.utils.date_utils import datetime_from_nc_time
from ... import path_testdata, path_resources


class TestL3Processing:
    """Tests for `l3 processing` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        cls.logger = create_test_logger()
        print("Setting up TestL3Processing class")
        cls.root_path = "../../"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../../../"

        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_configuration(path_config=cls.config_file)

        # Set up resources before tests.

        cls.lo_file = str(cls.configuration["optional_settings"]["land_ocean_mask"])
        cls.sample_lo_mask = rd.read_mask(cls.logger, cls.lo_file)
        cls.li_file = str(cls.configuration["optional_settings"]["land_ice_mask"])
        cls.sample_li_mask = rd.read_mask(cls.logger, cls.li_file)
        cls.sample_eq = ['2010']
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = rd.read_load_love_numbers(cls.logger, file_name=lovefile)

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestL3Processing class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_prepare_land_ocean_masks(self) -> None:
        """
        Test the function prepare_land_ocean_masks by .....

        file_name_lo_mask:
            Path and name to the land-ocean mask

        file_name_ice_mask:
            Path and name to the ice mask

        The function tests:
        1: without ice masking
        - Correct shape of the land-ocean mask
        - Known land grids are true, known ocean cells are false
        2: with ice masking
        - Correct shape of the land-ocean mask
        - Correct shape of the no-ice mask
        - land-ocean mask: Known land grids are true, known ocean cells are false, known ice cells are true
        - no-ice mask: Known land grids are true, known ocean cells are false, known ice cells are false

        """
        file_name_lo_mask = os.path.join(path_resources, 'masks',
                                         'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc')
        file_name_ice_mask = os.path.join(path_resources, 'masks', 'ice_mask.nc')

        lo_mask = l3.prepare_land_ocean_masks(logger=self.logger, file_land_ocean_mask=file_name_lo_mask)
        assert lo_mask.shape == (180, 360)
        assert lo_mask.grid[50, 90]  # land
        assert lo_mask.grid[90, 180] is np.False_  # ocean
        assert lo_mask.grid[175, 10]  # Antarctica

        lo_mask, lo_mask_wo_ice = l3.prepare_land_ocean_masks(logger=self.logger,
                                                              file_land_ocean_mask=file_name_lo_mask,
                                                              file_ice_mask=file_name_ice_mask)
        assert lo_mask.shape == (180, 360)
        assert lo_mask.grid[50, 90]  # land
        assert lo_mask.grid[90, 180] is np.False_  # ocean
        assert lo_mask.grid[175, 10]  # Antarctica

        assert lo_mask_wo_ice.shape == (180, 360)
        assert lo_mask_wo_ice.grid[50, 90]  # land
        assert lo_mask_wo_ice.grid[90, 180] is np.False_  # ocean
        assert lo_mask_wo_ice.grid[175, 10] is np.False_  # Antarctica

        file_icemask_wrong_coordinates = os.path.join(path_testdata, 'processing_testdata', 'ice_mask_misfit.nc')
        lo_mask, lo_mask_wo_ice = l3.prepare_land_ocean_masks(logger=self.logger,
                                                              file_land_ocean_mask=file_name_lo_mask,
                                                              file_ice_mask=file_icemask_wrong_coordinates)
        assert np.allclose(lo_mask_wo_ice.lon, np.arange(0.5, 360, 1))

    def test_tws_processing(self):
        input_data = rd.read_nc(os.path.join(path_testdata, "processing_testdata",
                                             "gsm_ddk3_gia_spherical_fulltimeseries.nc"))
        input_grid = Grid3DObject(logger=self.logger,
                                  grid=input_data['GRACE_WTH']['value'],
                                  dates=datetime_from_nc_time(logger=self.logger,
                                                              time_values=input_data['time']['value'],
                                                              time_attributes=input_data['time']['attributes']),
                                  lon=input_data['lon']['value'],
                                  lat=input_data['lat']['value'])
        list_earthquakes_filenames = []

        tws, tws_std = l3.tws_processing(logger=self.logger,
                                         input_ewh_grid=input_grid,
                                         file_land_ocean_mask=self.lo_file,
                                         file_ice_mask=self.li_file,
                                         list_earthquakes=list_earthquakes_filenames,
                                         domain='land')

        reference_data = rd.read_nc(os.path.join(path_testdata, "processing_testdata", "twsa.nc"))
        tws_ref = reference_data['tws']['value']
        np.testing.assert_allclose(tws.grid[0, :, :], tws_ref[0, :, :], equal_nan=True)

        lo_file_incorrect = os.path.join(path_testdata, "processing_testdata",
                                         "Land_Ocean_mask_fraction_05deg_based_on_ESA_150m_land_ocean_mask.nc")

        with pytest.raises(ValueError):
            l3.tws_processing(logger=self.logger,
                              input_ewh_grid=input_grid,
                              file_land_ocean_mask=lo_file_incorrect,
                              list_earthquakes=list_earthquakes_filenames,
                              domain='land')

    def test_obp_processing(self):
        input_data = rd.read_nc(os.path.join(path_testdata, "processing_testdata",
                                             "gsm_ddk3_gia_spherical_fulltimeseries.nc"))
        input_grid = Grid3DObject(logger=self.logger,
                                  grid=input_data['GRACE_WTH']['value'][0:12],
                                  dates=datetime_from_nc_time(logger=self.logger,
                                                              time_values=input_data['time']['value'][0:12],
                                                              time_attributes=input_data['time']['attributes']),
                                  lon=input_data['lon']['value'],
                                  lat=input_data['lat']['value'])
        list_earthquakes_filenames = []
        sle_grid, sle_std_grid, residual_obp_grid, residual_obp_std_grid = (
            l3.obp_processing(logger=self.logger,
                              input_ewh_grid=input_grid,
                              file_land_ocean_mask=self.lo_file,
                              love_numbers=self.sample_love_numbers,
                              list_earthquakes=list_earthquakes_filenames,
                              num_iterations_sle=1,
                              n_max_sle=20))
        # Test that sle_grid+residual_obp_grid equals the input grid (with factor)
        # factor m -> hPa
        water_density = get_constant('water_density')
        standard_gravity = get_constant('standard_gravity_acceleration_pole')
        factor = water_density * standard_gravity / 100
        grid_sum = (sle_grid.grid + residual_obp_grid.grid) / factor
        input_grid_masked = input_grid.grid * ~self.sample_lo_mask.grid
        assert np.allclose(grid_sum, input_grid_masked)

        # Test masking
        assert np.all(sle_grid.grid[:, 90, 180] != 0)
        assert np.all(sle_grid.grid[:, 45, 70] == 0)
        assert np.all(sle_std_grid.grid[:, 90, 180] != 0)
        assert np.all(sle_std_grid.grid[:, 45, 70] == 0)
        assert np.all(residual_obp_grid.grid[:, 90, 180] != 0)
        assert np.all(residual_obp_grid.grid[:, 45, 70] == 0)
        assert np.all(residual_obp_std_grid.grid[:, 90, 180] != 0)
        assert np.all(residual_obp_std_grid.grid[:, 45, 70] == 0)

        # Test standard deviations
        assert np.allclose(sle_std_grid.grid, sle_std_grid.grid[0, :, :])
        masked = np.where(residual_obp_std_grid.grid == 0, np.nan, residual_obp_std_grid.grid)
        min_vals = np.nanmin(masked, axis=(1, 2))
        max_vals = np.nanmax(masked, axis=(1, 2))
        assert np.allclose(min_vals, max_vals, equal_nan=True)

        with pytest.raises(ValueError):
            l3.obp_processing(logger=self.logger,
                              input_ewh_grid=input_grid,
                              file_land_ocean_mask=self.lo_file,
                              love_numbers=self.sample_love_numbers,
                              list_earthquakes=list_earthquakes_filenames,
                              num_iterations_sle=-1,
                              n_max_sle=20)
        with pytest.raises(ValueError):
            l3.obp_processing(logger=self.logger,
                              input_ewh_grid=input_grid,
                              file_land_ocean_mask=self.lo_file,
                              love_numbers=self.sample_love_numbers,
                              list_earthquakes=list_earthquakes_filenames,
                              num_iterations_sle=1,
                              n_max_sle=-1.5)

    def test_reformat_shc(self):
        c = np.array([[1, 0, 0],
                      [2, 3, 0],
                      [4, 5, 6]])

        s = np.array([[0, 0, 0],
                      [0, 7, 0],
                      [0, 8, 9]])
        shc = [SHObject(self.logger, dt.date(2000, 1, 1), c, s),
               SHObject(self.logger, dt.date(2001, 1, 1), c.copy() * 100, s.copy() * 100)]

        output_reference = (
            np.array([[1, 100], [2, 200], [4, 400], [3, 300], [7, 700], [5, 500], [8, 800], [6, 600], [9, 900]]))
        vectorized_shc = l3.reformat_shc(shc)

        assert np.allclose(output_reference, vectorized_shc)

    def test_im_processing(self):
        input_file = os.path.join(path_testdata, "processing_testdata", 'GRAVIS-2B_GFZOP_0603_NFIL_0004.sh.nc')
        input_shc = rd.read_shnc_coeff_2_SHObject(logger=self.logger,
                                                  filename=input_file,
                                                  variable_name='SHM')

        ref_output_filename = os.path.join(path_testdata, "processing_testdata", 'GIS_grid.nc')
        ref_output_nc = rd.read_nc(file_name=ref_output_filename)

        # read sensitivity kernel
        filename_sens_kernel = os.path.join(path_resources, "Sensitivity_Kernels", "Eta_and_grid_information_GIS.nc")
        filenname_love = os.path.join(path_resources, "love", "Load_Love2_CF.dat")
        load_love = rd.read_load_love_numbers(logger=self.logger, file_name=filenname_love)
        output_ice, output_ice_std = l3.im_processing(shc=input_shc,
                                                      file_name_sensitivity_kernel=filename_sens_kernel,
                                                      love_numbers=load_love,
                                                      logger=self.logger)

        assert np.allclose(ref_output_nc['dm']['value'], output_ice.grid, equal_nan=True)
        assert np.all(np.isnan(output_ice_std.grid[:, 6, 6]))
        assert np.all(output_ice_std.grid[:, 16, 16] == output_ice_std.grid[0, 16, 16])

        nmax = 20
        input_shc = [SHObject(logger=self.logger,
                              date=s.date,
                              cnm=s.cnm[0: nmax + 1, 0: nmax + 1],
                              snm=s.snm[0: nmax + 1, 0: nmax + 1])
                     for s in input_shc]
        output_ice, output_ice_std = l3.im_processing(shc=input_shc,
                                                      file_name_sensitivity_kernel=filename_sens_kernel,
                                                      love_numbers=load_love,
                                                      logger=self.logger)
        assert np.all(np.isnan(output_ice_std.grid[:, 6, 6]))

        nmax_new = 150
        nmax = input_shc[0].get_max_degree()
        input_shc_new = []
        for s in input_shc:
            cnm = np.zeros((nmax_new + 1, nmax_new + 1))
            snm = np.zeros((nmax_new + 1, nmax_new + 1))
            cnm[0:nmax + 1, 0:nmax + 1] = s.cnm
            snm[0:nmax + 1, 0:nmax + 1] = s.snm
            input_shc_new.append(SHObject(logger=self.logger, date=s.date, cnm=cnm, snm=snm))
        output_ice, output_ice_std = l3.im_processing(shc=input_shc_new,
                                                      file_name_sensitivity_kernel=filename_sens_kernel,
                                                      love_numbers=load_love,
                                                      logger=self.logger)

        assert np.all(np.isnan(output_ice_std.grid[:, 6, 6]))
        assert np.all(output_ice_std.grid[:, 16, 16] == output_ice_std.grid[0, 16, 16])
