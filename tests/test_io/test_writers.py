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

from os_l3_publication.datamodels.shc import SHObject
from os_l3_publication.io.writers import write_nc


class TestIO:
    """Tests for `io` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestIO class")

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
        Tests the write_nc function from the writers module to ensure it raises a ValueError when given incorrect or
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

    def test_SHObject(self):
        """
        Tests the class `SHObject` from the `readers` module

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
