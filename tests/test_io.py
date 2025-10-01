#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `os_l3_publication` package."""

import os
import datetime as dt
import numpy as np
import netCDF4
import pytest

import os_l3_publication.datamodels.shc
from os_l3_publication.datamodels.shc import SHObject
import os_l3_publication.io.readers as osio
import os_l3_publication.io.writers as write_nc
from . import path_testdata, path_resources


class TestIO:
    """Tests for `io` part of the package."""

    root_path = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestIO class")
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestIO class")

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
        folder_name = os.path.join(path_testdata, 'GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered')

        sh_objects = osio.read_folder_gfc(folder_name)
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
        - The .gfc file is located in the specified folder path 'test_data/GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered'.
        - The specific file being tested is "GSM-2_2018152-2018181_GRFO_GFZOP_BB01_0601.gfc".
        - Asserts are used to check the validity of the data read from the .gfc file.
        """
        folder_name = os.path.join(path_testdata, 'GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered')
        file_name = os.path.join(folder_name, "GSM-2_2018152-2018181_GRFO_GFZOP_BB01_0601.gfc")

        sh_object = osio.read_gfc(file_name)
        assert isinstance(sh_object, os_l3_publication.datamodels.shc.SHObject)
        assert sh_object.date == dt.datetime(2018, 6, 15, 12, 0)
        assert sh_object.cnm.shape == (97, 97)
        assert sh_object.snm.shape == (97, 97)
        assert sh_object.cnm[1, 0] == sh_object.snm[1, 0]

        sh_object = osio.read_gfc(file_name, max_degree=60)
        assert sh_object.cnm.shape == (61, 61)
        assert sh_object.snm.shape == (61, 61)

        file_name = os.path.join(path_resources, 'gia', 'ICE-6G_D-STOKES_GraceApprox.gfc_2000_01_01.gfc')
        sh_object = osio.read_gfc(file_name, max_degree=None)
        assert isinstance(sh_object, os_l3_publication.datamodels.shc.SHObject)
        assert sh_object.date == dt.datetime(2010, 1, 1, 0, 0)
        assert sh_object.cnm.shape == (257, 257)
        assert sh_object.snm.shape == (257, 257)

    def test_write_nc_ok(self):
        """
        Test case to validate the functionality of the `write_nc` function.

        This test will:
        - Define test parameters, including filename, dimensions and their names, units, variables, their names,
            units, and dimensions.
        - Call the `write_nc` function with the defined parameters.
        - Ensure that the NetCDF file is created successfully.
        - Open the generated NetCDF file and verify its contents:
            - Check that all variable and dimension names are present in the file.
            - Assert that the data for each variable matches the expected data.
            - Assert that the data for each dimension matches the expected data.
        - Remove the created file after validation.
        """
        # Enter test parameters
        filename = "test.nc"
        dimensions = [np.arange(10), np.arange(20)]
        dimension_names = ["dim1", "dim2"]
        dimension_units = ["meters", "seconds"]
        variables = [np.ones((10, 20)), np.zeros((10, 20))]
        variable_names = ["var1", "var2"]
        variable_units = ["unit1", "unit2"]
        variable_dimensions = [["dim1", "dim2"], ["dim1", "dim2"]]

        # Execute the method with test parameters
        write_nc(
            filename=filename, dimensions=dimensions, dimension_names=dimension_names,
            dimension_units=dimension_units, variables=variables,
            variable_names=variable_names, variable_units=variable_units,
            variable_dimensions=variable_dimensions
        )

        # Check that the file got created
        assert os.path.isfile(filename)

        # Read the file back in and validate contents
        with netCDF4.Dataset(filename) as ds:
            assert set(ds.variables.keys()) == set(variable_names + dimension_names)
            for name in variable_names:
                assert ds.variables[name][:].tolist() == variables[variable_names.index(name)].tolist()
            for name in dimension_names:
                assert ds.variables[name][:].tolist() == dimensions[dimension_names.index(name)].tolist()
        os.remove(filename)

    def test_write_nc_exception(self):
        """
        Tests the write_nc function from the osio module to ensure it raises a ValueError when given incorrect or
        incompatible inputs.

        Parameters:
          None

        Sets up variables including:
        - filename: Name of the output NetCDF file to be created.
        - dimensions: List containing arrays representing the dimensions of the data.
        - dimension_names: List of names for each dimension, intentionally left empty to trigger the exception.
        - dimension_units: List of units corresponding to each dimension.
        - variables: List of arrays representing variables to be stored in the NetCDF file.
        - variable_names: List of names for each variable.
        - variable_units: List of units for each variable.
        - variable_dimensions: List mapping each variable to its corresponding dimension names.

        The test asserts that calling the write_nc function with these parameters raises a ValueError,
        indicating the input is not valid for file creation, typically due to mismatching dimension and variable
        specifications. It attempts to delete the created file afterwards, even if an error is raised.
        """
        filename = "test.nc"
        dimensions = [np.arange(10)]
        dimension_names = []
        dimension_units = ["meters"]
        variables = [np.ones(10)]
        variable_names = ["var1"]
        variable_units = ["unit1"]
        variable_dimensions = [["dim1"]]

        # Execute the function
        with pytest.raises(ValueError):
            write_nc(
                filename=filename, dimensions=dimensions, dimension_names=dimension_names,
                dimension_units=dimension_units, variables=variables,
                variable_names=variable_names, variable_units=variable_units,
                variable_dimensions=variable_dimensions
            )
        os.remove(filename)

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
        file_name = os.path.join(path_testdata, 'grid_parameters_360x180.dat')
        grid_definition = osio.read_grid_definition(file_name)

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

        A nonexistent file path 'test_data/invalid/grid_parameters_360x180_no.dat' is used as input.
        """
        nonexistent_file = os.path.join(path_testdata, 'invalid', 'grid_parameters_360x180_no.dat')

        with pytest.raises(FileNotFoundError):
            osio.read_grid_definition(nonexistent_file)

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
        file_name = os.path.join(path_testdata, 'GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0003.dat')

        dates, c20, c21, s21, c30 = osio.read_lowdegree_coefficients(file_name)
        assert len(dates) == 228
        assert len(c20) == 228
        assert len(c21) == 228
        assert len(s21) == 228
        assert len(c30) == 228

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
        file_name = os.path.join(path_testdata, 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask.nc')
        file_content = osio.read_nc(file_name)
        assert "land_mask" in file_content
        assert file_content["land_fraction"]["attributes"]["spatial_resolution"] == '1-degree'

    def test_read_mask(self) -> None:
        """
        Tests the functionality of the `read_mask` method from the `osio` module.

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
        file_name = os.path.join(path_testdata, 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask.nc')
        mask = osio.read_mask(file_name)

        assert mask.grid.shape == (180, 360)
        assert mask.grid.dtype == bool
        assert mask.lon.shape == (360,)
        assert mask.lat.shape == (180,)

        assert mask.grid[90, 200]
        assert mask.grid[90, 0] is np.False_

        file_name = os.path.join(path_testdata,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid.nc')
        with pytest.raises(ValueError):
            osio.read_mask(file_name)

        file_name = os.path.join(path_testdata,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid3.nc')
        with pytest.raises(ValueError):
            osio.read_mask(file_name)

        file_name = os.path.join(path_testdata,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid4.nc')
        with pytest.raises(ValueError):
            osio.read_mask(file_name)

        file_name = os.path.join(path_testdata,
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid2.nc')
        mask = osio.read_mask(file_name)
        assert mask.grid.shape == (180, 360)
        assert mask.grid.dtype == bool
        assert mask.lon.shape == (360,)
        assert mask.lat.shape == (180,)

        assert mask.grid[90, 200]
        assert mask.grid[90, 0] is np.False_
        assert mask.grid[159, 98]

    def test_read_load_love_numbers(self) -> None:
        """
        Tests the function `read_load_love_numbers` from the `osio` module to ensure it reads Load Love numbers from a
        specified file correctly.

        The test checks the following conditions:
        - The returned object is a dictionary.
        - Required keys 'degree', 'h', 'k', and 'l' are present in the dictionary.
        - The maximum and minimum values of 'degree' are 1024 and 0, respectively.
        - The length of 'degree', 'h', 'k', and 'l' lists should be 1025.
        - Specific values in 'h', 'k', and 'l' lists match expected approximate values.

        The file 'test_data/Load_Love2_CF.dat' is used as input for the test.
        """
        file_name = os.path.join(path_testdata, 'Load_Love2_CF.dat')

        lln = osio.read_load_love_numbers(file_name=file_name)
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
        Tests the class `SHObject` from the `osio` module

        The test checks the following conditions:
        - The date is stored correctly.
        - cnm and snm are stored correctly
        - Non-matching shapes of cnm and snm raises a `ValueError`.
        - class function get_max_degree returns correct value
        """
        shc = SHObject(dt.date(2020, 1, 1), np.ones((3, 3)), np.ones((3, 3)))
        assert shc.date == dt.date(2020, 1, 1)
        np.testing.assert_array_equal(shc.cnm, np.ones((3, 3)))
        np.testing.assert_array_equal(shc.snm, np.ones((3, 3)))

        with pytest.raises(ValueError):
            SHObject(dt.date(2020, 1, 1), np.ones((2, 2)), np.ones((3, 3)))

        assert shc.get_max_degree() == 2

    def test_read_shnc_coeff_2_shobject(self):
        """
        Test the reading function for old SHNC tools netcdf file for sh coefficients

        The test checks the following conditions:
        - The date is stored correctly.
        - cnm and snm are stored correctly
        """
        testfile = os.path.join(path_testdata, 'ICE-6G_D-STOKES_GraceApprox.sh.nc')
        gia_SHObject = osio.read_shnc_coeff_2_SHObject(testfile, 'GIA')[0]
        assert gia_SHObject.date == dt.date(2000, 1, 1)
        assert gia_SHObject.cnm[0, 0] == 0
        assert gia_SHObject.cnm[5, 20] == 0
        assert gia_SHObject.snm[0, 0] == 0
        assert gia_SHObject.snm[10, 0] == 0
        assert gia_SHObject.snm[5, 20] == 0

        assert gia_SHObject.cnm[4, 2] == pytest.approx(-.559333827000E-11, 10**(-13))
        assert gia_SHObject.snm[4, 2] == pytest.approx(0.521413944000E-12, 10**(-13))
