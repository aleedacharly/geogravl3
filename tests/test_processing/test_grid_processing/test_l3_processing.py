#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `l3_processing` package."""

import os

import numpy as np
import datetime as dt

import os_l3_publication.processing.grid_processing.l3_processing as l3
import os_l3_publication.io.readers as rd
from os_l3_publication.config import load_configuration
from os_l3_publication.datamodels.grids import Grid3DObject
from os_l3_publication.datamodels.shc import SHObject
from os_l3_publication.utils.utils import datetime_from_nc_time, create_test_logger, get_eq_filenames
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
        cls.sample_lo_mask = rd.read_mask(cls.lo_file)
        cls.li_file = str(cls.configuration["optional_settings"]["land_ice_mask"])
        cls.sample_li_mask = rd.read_mask(cls.li_file)
        cls.sample_eq = ['2010']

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

    def test_tws_processing(self):
        input_data = rd.read_nc(os.path.join(path_testdata, "gsm_ddk3_gia_spherical.nc"))
        input_grid = Grid3DObject(grid=input_data['GRACE_WTH']['value'],
                                  dates=datetime_from_nc_time(input_data['time']['value'],
                                                              input_data['time']['attributes']),
                                  lon=input_data['lon']['value'],
                                  lat=input_data['lat']['value'])
        list_earthquakes_filenames = get_eq_filenames(self.sample_eq)

        tws, tws_std = l3.tws_processing(logger=self.logger,
                                         input_ewh_grid=input_grid,
                                         file_land_ocean_mask=self.lo_file,
                                         file_ice_mask=self.li_file,
                                         list_earthquakes=list_earthquakes_filenames,
                                         domain='land')

        reference_data = rd.read_nc(os.path.join(path_testdata, "twsa.nc"))
        tws_ref = reference_data['tws']['value']
        assert np.allclose(tws.grid, tws_ref, equal_nan=True)

    def test_reformat_shc(self):
        c = np.array([[1, 0, 0],
                      [2, 3, 0],
                      [4, 5, 6]])

        s = np.array([[0, 0, 0],
                      [0, 7, 0],
                      [0, 8, 9]])
        shc = [SHObject(dt.date(2000, 1, 1), c, s),
               SHObject(dt.date(2001, 1, 1), c.copy() * 100, s.copy() * 100)]

        output_reference = (
            np.array([[1, 100], [2, 200], [4, 400], [3, 300], [7, 700], [5, 500], [8, 800], [6, 600], [9, 900]]))
        vectorized_shc = l3.reformat_shc(shc)

        assert np.allclose(output_reference, vectorized_shc)

    def test_im_processing(self):

        input_file = os.path.join(path_testdata, 'GRAVIS-2B_GFZOP_0603_NFIL_0004.sh.nc')
        input_shc = rd.read_shnc_coeff_2_SHObject(filename=input_file, variable_name='SHM')

        ref_output_filename = os.path.join(path_testdata, 'GIS_grid.nc')
        ref_output_nc = rd.read_nc(file_name=ref_output_filename)

        # read sensitivity kernel
        filename_sens_kernel = os.path.join(path_resources, "Sensitivity_Kernels", "Eta_and_grid_information_GIS.nc")
        filenname_love = os.path.join(path_resources, "love", "Load_Love2_CF.dat")
        load_love = rd.read_load_love_numbers(file_name=filenname_love)
        output_ice, output_ice_std = l3.im_processing(shc=input_shc,
                                                      file_name_sensitivity_kernel=filename_sens_kernel,
                                                      love_numbers=load_love,
                                                      logger=self.logger)

        assert np.allclose(ref_output_nc['dm']['value'], output_ice.grid, equal_nan=True)
        assert np.all(np.isnan(output_ice_std.grid[:, 6, 6]))
        assert np.all(output_ice_std.grid[:, 16, 16] == output_ice_std.grid[0, 16, 16])

