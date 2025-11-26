#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `geogravl3.io.readers` package."""

import os
import datetime as dt
import pytest
import json

import numpy as np

from geogravl3.datamodels.shc import SHObject
import geogravl3.io.readers as rd
from geogravl3.utils.utils import create_test_logger
from .. import path_testdata, path_resources
from geogravl3.io.readers import read_ice_basins_from_kernel
from geogravl3.io.writers import write_spherical_harmonic_coefficients_to_netcdf
from geogravl3.io.readers import read_spherical_harmonic_coefficients_from_netcdf


class TestReaders:
    """Tests for `io.readers` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestReaders class")
        cls.logger = create_test_logger()
        cls.test_folder = os.path.join(path_testdata, "io_testdata")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestReaders class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_read_folder_gfc(self) -> None:
        """
        Test the function read_folder_gfc by reading data from a given folder.

        folder_name:
            Path to the folder containing the data to be read.

        The function tests:
        - Correct number of date entries read.
        - Correct shape of the cnm array.
        - Correct shape of the snm array.
        """
        folder_name = os.path.join(self.test_folder, 'GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered')

        sh_objects = rd.read_folder_gfc(logger=self.logger, file_list=folder_name)
        assert len(sh_objects) == 70
        assert sh_objects[0].date == dt.datetime(2018, 6, 15, 12, 0)
        assert sh_objects[0].cnm.shape == (97, 97)
        assert sh_objects[0].snm.shape == (97, 97)

    def test_read_gfc(self) -> None:
        """
        Test for the functions read_folder_gfc and read_gfc.

        Verifies that the read_gfc function correctly reads and parses the data
        from a .gfc file. This includes:
        1. Ensuring that the coefficients cnm and snm are correctly retrieved
           as zero matrices of size 96x96.
        2. Confirming that the date information is correctly retrieved and parsed.
        3. Reading the same file with max_degree set to 60 has to result in cnm, snm shape of (61,61)
        3. Ensures the correct reading of a gfc file without date and with max_degree to be read from file

        In this test:
        - The .gfc file is located in the specified folder path 'data/GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered'.
        - The specific file being tested is "GSM-2_2018152-2018181_GRFO_GFZOP_BB01_0601.gfc".
        - Asserts are used to check the validity of the data read from the .gfc file.
        """
        folder_name = os.path.join(self.test_folder, 'GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered')
        file_name = os.path.join(folder_name, "GSM-2_2018152-2018181_GRFO_GFZOP_BB01_0601.gfc")

        sh_object = rd.read_gfc(logger=self.logger, file_name=file_name)
        assert isinstance(sh_object, SHObject)
        assert sh_object.date == dt.datetime(2018, 6, 15, 12, 0)
        assert sh_object.cnm.shape == (97, 97)
        assert sh_object.snm.shape == (97, 97)
        assert sh_object.cnm[1, 0] == sh_object.snm[1, 0]

        sh_object = rd.read_gfc(logger=self.logger, file_name=file_name, max_degree=60)
        assert sh_object.cnm.shape == (61, 61)
        assert sh_object.snm.shape == (61, 61)

        file_name = os.path.join(path_resources, 'gia', 'ICE-6G_D-STOKES_GraceApprox.gfc_2000_01_01.gfc')
        sh_object = rd.read_gfc(logger=self.logger, file_name=file_name, max_degree=None)
        assert isinstance(sh_object, SHObject)
        assert sh_object.date == dt.datetime(2010, 1, 1, 0, 0)
        assert sh_object.cnm.shape == (257, 257)
        assert sh_object.snm.shape == (257, 257)

    def test_read_grid_definition(self) -> None:
        """
        Tests the functionality of reading a grid definition from a file and validating its contents.

        This test reads a grid definition from a specified file and checks if the content is a dictionary with
        certain keys. It asserts that each key corresponds to a value of type numpy.float64. Furthermore, it verifies
        that the numerical values for 'xsize', 'ysize', 'xfirst', 'yfirst', 'xinc', and 'yinc' are approximately equal
        to expected values using pytest's approximation function.

        Raises:
            AssertionError: If any of the expected keys are not present in the grid definition, or if any of the
            retrieved values do not match the expected data type or value.
        """
        file_name = os.path.join(path_resources, 'grid', 'grid_parameters_360x180.dat')
        grid_definition = rd.read_grid_definition(file_name)

        assert isinstance(grid_definition, dict) is True
        keys = ['xsize', 'ysize', 'xfirst', 'yfirst', 'xinc', 'yinc']
        for k in keys:
            assert k in grid_definition
            assert grid_definition[k].dtype == np.float64

        assert grid_definition['xsize'] == pytest.approx(360)
        assert grid_definition['ysize'] == pytest.approx(180)
        assert grid_definition['xfirst'] == pytest.approx(0.5)
        assert grid_definition['yfirst'] == pytest.approx(89.5)
        assert grid_definition['xinc'] == pytest.approx(1)
        assert grid_definition['yinc'] == pytest.approx(-1)

    def test_read_grid_definition_nonexistent_file(self):
        """
        Tests the behavior of the `read_grid_definition` function when a nonexistent file is provided as input.

        This test ensures that the appropriate exception (`FileNotFoundError`) is raised by the function when
        attempting to read a grid definition from a file that does not exist. The objective is to check the
        function's robustness in handling missing file scenarios, which is a common edge case in file I/O operations.

        A nonexistent file path 'data/invalid/grid_parameters_360x180_no.dat' is used as input.
        """
        nonexistent_file = os.path.join(path_resources, 'grid_parameters_360x180_no.dat')

        with pytest.raises(FileNotFoundError):
            rd.read_grid_definition(nonexistent_file)

    def test_read_lowdegree_coefficients(self) -> None:
        """
        Tests the `read_lowdegree_coefficients` function by verifying that the data read from the file contains the
        expected number of records and that the first elements of the returned lists match predetermined values.

        Uses:
        - file_name: Specifies the path to the data file containing coefficients.
        - dates: List of date values extracted from the file.
        - c20, c21, s21, c30: Lists of coefficients extracted from the file.

        Assertions:
        - Ensures each list contains 228 items.
        - Verifies that the first date, c20, c30, c21, and s21 values approximately match expected predetermined
            values with specified relative tolerance.
        """
        file_name = os.path.join(self.test_folder, 'GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0004.dat')

        dates, c20, c21, s21, c30 = rd.read_lowdegree_coefficients(file_name)
        assert len(dates) == 248
        assert len(c20) == 248
        assert len(c21) == 248
        assert len(s21) == 248
        assert len(c30) == 248

        assert dt.datetime.date(dates[0]).year == 2002
        assert dt.datetime.date(dates[0]).month == 4
        assert dt.datetime.date(dates[0]).day == 5
        assert c20[0] == pytest.approx(-0.484165144297 * 10 ** -3)
        assert c30[0] == pytest.approx(0.957283065790 * 10 ** -6)
        assert c21[0] == pytest.approx(-.234301737521 * 10 ** -9)
        assert s21[0] == pytest.approx(0.137781183935 * 10 ** -8)

    def test_read_nc_(self):
        """
        Tests the functionality to read NetCDF files and verify their contents.

        This test checks whether the specified NetCDF file can be successfully read
        and verifies that certain expected keys and attributes are present in the
        file's content. Specifically, it ensures that the keys 'land_mask' and
        'land_fraction' exist in the file content, and that the 'land_fraction'
        key contains an attribute 'spatial_resolution' with the value '1-degree'.

        file_name: The path to the NetCDF file being tested.
        file_content: The content read from the specified NetCDF file.

        Assertions:
        - Checks if the key 'land_mask' is present in the file content.
        - Verifies that the 'land_fraction' key contains an attribute
          'spatial_resolution' with the value '1-degree'.
        """
        file_name = os.path.join(path_resources, 'masks',
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc')
        file_content = rd.read_nc(file_name)
        assert "land_mask" in file_content
        assert file_content["land_mask"]["attributes"]["spatial_resolution"] == '1-degree'

    def test_read_mask(self) -> None:
        """
        Tests the functionality of the `read_mask` method from the `readers` module.

        This method is designed to verify if a land-ocean mask file is read correctly from the provided file name.
        The test ensures:
        - The shape of the mask is as expected for a dataset with global coverage at 1-degree resolution
            (180 latitudes, 360 longitudes).
        - The data type of the mask is boolean, indicating binary land-ocean distinction.
        - Specific locations in the mask are correctly identified as land or ocean. For instance, checks if the
            location at latitude index 90, longitude index 200 is land, and the location at latitude index 90,
            longitude index 0 is ocean.
        - The provided mask does not contain a field which can be understood as mask raises a 'ValueError'
        - The provided mask does not contain dimension lat raises a 'ValueError'
        - The provided mask does not contain dimension lon raises a 'ValueError'
        - The provided mask does not contain a field labeled with mask, the next variable is read as valid mask
        """
        file_name = os.path.join(path_resources, 'masks',
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc')
        mask = rd.read_mask(logger=self.logger, file_name=file_name)

        assert mask.grid.shape == (180, 360)
        assert mask.grid.dtype == bool
        assert mask.lon.shape == (360,)
        assert mask.lat.shape == (180,)

        assert mask.grid[90, 0] is np.False_

        file_name = os.path.join(self.test_folder,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid.nc')
        with pytest.raises(ValueError):
            rd.read_mask(logger=self.logger, file_name=file_name)

        file_name = os.path.join(self.test_folder,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid3.nc')
        with pytest.raises(ValueError):
            rd.read_mask(logger=self.logger, file_name=file_name)

        file_name = os.path.join(self.test_folder,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid4.nc')
        with pytest.raises(ValueError):
            rd.read_mask(logger=self.logger, file_name=file_name)

        file_name = os.path.join(self.test_folder,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid2.nc')
        mask = rd.read_mask(logger=self.logger, file_name=file_name)
        assert mask.grid.shape == (180, 360)
        assert mask.grid.dtype == bool
        assert mask.lon.shape == (360,)
        assert mask.lat.shape == (180,)

        assert mask.grid[90, 200]
        assert mask.grid[90, 0] is np.False_
        assert mask.grid[159, 98]

    def test_read_load_love_numbers(self) -> None:
        """
        Tests the function `read_load_love_numbers` from the `readers` module to ensure it reads Load Love numbers
        from a specified file correctly.

        The test checks the following conditions:
        - The returned object is a dictionary.
        - Required keys 'degree', 'h', 'k', and 'l' are present in the dictionary.
        - The maximum and minimum values of 'degree' are 1024 and 0, respectively.
        - The length of 'degree', 'h', 'k', and 'l' lists should be 1025.
        - Specific values in 'h', 'k', and 'l' lists match expected approximate values.

        The file 'data/Load_Love2_CF.dat' is used as input for the test.
        """
        file_name = os.path.join(path_resources, 'love', 'Load_Love2_CF.dat')

        lln = rd.read_load_love_numbers(logger=self.logger, file_name=file_name)
        assert isinstance(lln, dict) is True
        assert 'degree' in lln
        assert 'h' in lln
        assert 'k' in lln
        assert 'l' in lln

        assert np.max(lln['degree']) == 1024
        assert np.min(lln['degree']) == 0

        assert len(lln['degree']) == 1025
        assert len(lln['h']) == 1025
        assert len(lln['k']) == 1025
        assert len(lln['l']) == 1025

        assert lln['h'][1] == pytest.approx(-1.285877758)
        assert lln['l'][1] == pytest.approx(-0.8960817937)
        assert lln['k'][2] == pytest.approx(-0.3054020195)

    def test_SHObject(self):
        """
        Tests the class `SHObject` from the `readers` module

        The test checks the following conditions:
        - The date is stored correctly.
        - cnm and snm are stored correctly
        - Non-matching shapes of cnm and snm raises a `ValueError`.
        - class function get_max_degree returns correct value
        """
        shc = SHObject(logger=self.logger, date=dt.date(2020, 1, 1),
                       cnm=np.ones((3, 3)), snm=np.ones((3, 3)))
        assert shc.date == dt.date(2020, 1, 1)
        np.testing.assert_array_equal(shc.cnm, np.ones((3, 3)))
        np.testing.assert_array_equal(shc.snm, np.ones((3, 3)))

        with pytest.raises(ValueError):
            SHObject(logger=self.logger, date=dt.date(2020, 1, 1),
                     cnm=np.ones((2, 2)), snm=np.ones((3, 3)))

        assert shc.get_max_degree() == 2

    def test_read_shnc_coeff_2_shobject(self):
        """
        Test the reading function for old SHNC tools netcdf file for sh coefficients

        The test checks the following conditions:
        - The date is stored correctly.
        - cnm and snm are stored correctly
        """
        testfile = os.path.join(self.test_folder, 'gsm_mean_full_reduced_1.sh.nc')
        sh_object = rd.read_shnc_coeff_2_SHObject(logger=self.logger,
                                                  filename=testfile,
                                                  variable_name='SHM')[0]
        assert sh_object.date == dt.date(2018, 6, 15)
        assert sh_object.cnm[0, 0] == 0
        assert sh_object.cnm[5, 20] == 0
        assert sh_object.snm[0, 0] == 0
        assert sh_object.snm[10, 0] == 0
        assert sh_object.snm[5, 20] == 0

        assert sh_object.cnm[4, 2] == pytest.approx(1.947192138572068e-11, 10 ** (-13))
        assert sh_object.snm[4, 2] == pytest.approx(5.932937494322672e-11, 10 ** (-13))

    def test_read_region_geojson_valid(self, tmp_path):
        geojson_content = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "test_region"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
                    },
                }
            ],
        }
        geojson_path = tmp_path / "region.geojson"
        geojson_path.write_text(json.dumps(geojson_content))

        result = rd.read_region_geojson(logger=self.logger, file_path=str(geojson_path))
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["name"] == "test_region"
        assert "geometry" in result[0]

    def test_read_region_geojson_missing_file(self):
        with pytest.raises(FileNotFoundError):
            rd.read_region_geojson(logger=self.logger, file_path="non_existent.geojson")

    def test_read_region_geojson_invalid_json(self, tmp_path):
        invalid_path = tmp_path / "invalid.geojson"
        invalid_path.write_text("{invalid json}")
        with pytest.raises(ValueError):
            rd.read_region_geojson(logger=self.logger, file_path=str(invalid_path))

    def test_read_region_geojson_no_features(self, tmp_path):
        empty_geojson = {"type": "FeatureCollection", "features": []}
        empty_path = tmp_path / "empty.geojson"
        empty_path.write_text(json.dumps(empty_geojson))
        with pytest.raises(ValueError):
            rd.read_region_geojson(logger=self.logger, file_path=str(empty_path))

    def test_read_ice_basins_from_kernel(self, monkeypatch):
        """Test reading basins and area from a fake sensitivity kernel file."""

        fake_nc_data = {
            "Mask_basinnumbers": {"value": np.array([[1, 1, 0], [2, 2, 0]])},
            "area": {"value": np.ones((2, 3))},
        }

        def mock_read_nc(path):
            return fake_nc_data

        monkeypatch.setattr("geogravl3.io.readers.read_nc", mock_read_nc)
        result = read_ice_basins_from_kernel(logger=self.logger, file_path="fake_path.nc")
        assert 1 in result and 2 in result
        assert "mask" in result[1]
        assert result[1]["mask"].shape == (2, 3)
        assert np.all(result[1]["mask"][0, :2])
        assert np.all(result[2]["mask"][1, :2])

    def test_read_l2b_compact_shc(self, tmp_path):
        """Test reading compact L2B spherical harmonic coefficients."""

        # Create dummy SHObject
        cnm = np.array([[1.0, 0.0], [2.0, 3.0]])
        snm = np.array([[0.0, 0.0], [4.0, 5.0]])
        sh_list = [
            SHObject(logger=self.logger, date=dt.date(2020, 1, 1), cnm=cnm, snm=snm)
        ]

        outfile = tmp_path / "compact.nc"
        write_spherical_harmonic_coefficients_to_netcdf(
            logger=self.logger,
            filename=str(outfile),
            spherical_harmonic_objects=sh_list
        )

        # Now read it back
        read_back = read_spherical_harmonic_coefficients_from_netcdf(
            logger=self.logger,
            filename=str(outfile)
        )

        assert len(read_back) == 1
        recovered = read_back[0]
        np.testing.assert_array_equal(recovered.cnm, cnm)
        np.testing.assert_array_equal(recovered.snm, snm)
        assert recovered.date == dt.date(2020, 1, 1)

    def test_l2b_reader_type_decoding(self, tmp_path):
        """Ensure type decoding in reader works correctly for C and S values."""
        from geogravl3.io.writers import write_spherical_harmonic_coefficients_to_netcdf
        from geogravl3.io.readers import read_spherical_harmonic_coefficients_from_netcdf
        from geogravl3.datamodels.shc import SHObject

        cnm = np.array([[1, 0], [2, 3]])
        snm = np.array([[0, 0], [4, 5]])

        sh = SHObject(logger=self.logger, date=dt.date(2020, 2, 1), cnm=cnm, snm=snm)
        outfile = tmp_path / "decode.nc"

        write_spherical_harmonic_coefficients_to_netcdf(
            logger=self.logger,
            filename=str(outfile),
            spherical_harmonic_objects=[sh],
        )

        read_obj = read_spherical_harmonic_coefficients_from_netcdf(
            logger=self.logger,
            filename=str(outfile),
        )[0]

        np.testing.assert_array_equal(read_obj.cnm, cnm)
        np.testing.assert_array_equal(read_obj.snm, snm)
