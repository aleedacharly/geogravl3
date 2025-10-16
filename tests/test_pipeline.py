#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `os_l3_publication` package."""
import os
from tempfile import TemporaryDirectory
import pytest

from os_l3_publication.config.config import check_configuration
from os_l3_publication.config.json_config import load_json_configuration
from os_l3_publication.pipeline import run_pipeline
from os_l3_publication.utils.utils import create_test_logger
from . import path_testdata, path_resources


@pytest.fixture
def response():
    """
    Sample pytest fixture.

    See more at: https://doc.pytest.org/en/latest/explanation/fixtures.html
    """


class Test_Pipeline:
    """Tests for `pipeline` package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up Test_Pipeline class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down Test_Pipeline class")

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
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))

        # Test invalid value: mismatch between land-ocean and grid definition
        config['optional_settings']['domain'] = "land"  # have to be set to land to invoke the test
        config['optional_settings']['grid'] = os.path.join(path_resources, "grid", "grid_parameters_720x360.dat")
        with pytest.raises(ValueError):
            check_configuration(config_dict=config, logger=self.logger)

        # Test invalid value: mismatch between land-ocean and land-ice mask
        config['optional_settings']['land_ocean_mask'] = \
            os.path.join(path_testdata, "Land_Ocean_mask_fraction_0.5deg_based_on_ESA_150m_land_ocean_mask.nc")
        with pytest.raises(ValueError):
            check_configuration(config_dict=config, logger=self.logger)

    def test_run_pipeline(self):
        """Test the entire pipeline."""
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))

        with TemporaryDirectory() as td:
            config['default_settings']['output_folder'] = td
            run_pipeline(config_dict=config)

            # assert os.listdir(td)  # TODO: check for specific files and improve output validation


class Test_ResultObjects:
    """Tests for class `_ResultObjects`."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up Test_ResultObjects class")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down Test_ResultObjects class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")
