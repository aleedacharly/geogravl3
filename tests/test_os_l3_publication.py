#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `os_l3_publication` package."""
import os
import numpy as np
import pytest
import datetime as dt

import os_l3_publication
from os_l3_publication.config import load_configuration
from os_l3_publication.grid_objects import Grid3DObject
from os_l3_publication.io import SHObject
from os_l3_publication.os_l3_publication import check_configuration, PipelineResults
from . import path_testdata, path_resources


@pytest.fixture
def response():
    """
    Sample pytest fixture.

    See more at: https://doc.pytest.org/en/latest/explanation/fixtures.html
    """


class TestOs_l3_publication:
    """Tests for `os_l3_publication` package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up Test_Os_l3_publication class")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down Test_Os_l3_publication class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_check_configuration(self):
        """
        Test the consistency check of the configuration settings.

        This test ensures that:
        1. Non-matching grids in land-ocean mask and grid definition raises a `ValueError`.
        2. Non-matching grids in land-ocean mask and land-ice-mask raises a `ValueError`.
        """
        config = load_configuration(path=os.path.join(path_testdata, 'default_config.json'))

        # Test invalid value: mismatch between land-ocean and grid definition
        config['optional_settings']['domain'] = "land"  # have to be set to land to invoke the test
        config['optional_settings']['grid'] = os.path.join(path_resources, "grid", "grid_parameters_720x360.dat")
        with pytest.raises(ValueError):
            check_configuration(config)

        # Test invalid value: mismatch between land-ocean and land-ice mask
        config['optional_settings']['land_ocean_mask'] = \
            os.path.join(path_testdata, "Land_Ocean_mask_fraction_0.5deg_based_on_ESA_150m_land_ocean_mask.nc")
        with pytest.raises(ValueError):
            check_configuration(config)


class TestPipelineResults:
    """Tests for class `PipelineResults` package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestPipelineResults class")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestPipelineResults class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")


    def test_add(self):
        """
        Test the add function of the class.

        This test ensures that:
        1. That adding a list of SHObjects is correct.
        2. That adding a Grid3D object is correct
        3. Incorrect category raises a `ValueError`.
        """
        result_dict = PipelineResults()
        result1_shc = [SHObject(dt.date(2020,1,1), np.ones((3,3)), np.ones((3,3)))]
        result_dict.add("shc", "step1",  result1_shc)
        assert result_dict.data["shc"]["step1"][0].date == dt.date(2020,1,1)
        np.testing.assert_array_equal(result_dict.data["shc"]["step1"][0].cnm, result1_shc[0].cnm)
        np.testing.assert_array_equal(result_dict.data["shc"]["step1"][0].snm, result1_shc[0].snm)

        result1_grid = Grid3DObject(np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        result_dict.add("grid", "step1",  result1_grid)
        assert result_dict.data["grid"]["step1"].same_grid(result1_grid)

        with pytest.raises(ValueError):
            result_dict.add("invalid", "step1", result1_shc)


    def test_current(self):
        """
        Test the current function of the class.

        This test ensures that:
        1. That assessing the results before anything is stores rises a "RuntimeError".
        2. That adding a Grid3D object is correctly pointed to
        """
        result_dict = PipelineResults()
        with pytest.raises(RuntimeError):
            result_dict.current("shc")

        result1_grid = Grid3DObject(np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        result_dict.add("grid", "step1",  result1_grid)

        result2_grid = Grid3DObject(2*np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        result_dict.add("grid", "step2",  result2_grid)
        assert result_dict.current('grid').same_grid(result2_grid)
