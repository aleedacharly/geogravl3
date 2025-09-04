#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for `os_l3_publication` package."""

import pytest
import os_l3_publication
from os_l3_publication.config import load_configuration
from os_l3_publication.os_l3_publication import check_configuration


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

    def test_000_something(self):
        """Test something."""
        print(os_l3_publication.__version__)


    def test_check_configuration(self):
        """
        Test the consistency check of the configuration settings.

        This test ensures that:
        1. Non-matching grids in land-ocean mask and grid definition raises a `ValueError`.
        2. Non-matching grids in land-ocean mask and land-ice-mask raises a `ValueError`.
        """
        config = load_configuration(path='tests/test_data/default_config.json')

        # Test invalid value: mismatch between land-ocean and grid definition
        config['optional_settings']['domain'] = "land" # have to be set to land to invoke the test
        config['optional_settings']['grid'] = "def/grid/grid_parameters_720x360.dat"
        with pytest.raises(ValueError):
            check_configuration(config)

        # Test invalid value: mismatch between land-ocean and land-ice mask
        config['optional_settings']['land_ocean_mask'] = "tests/test_data/Land_Ocean_mask_fraction_0.5deg_based_on_ESA_150m_land_ocean_mask.nc"
        with pytest.raises(ValueError):
            check_configuration(config)
