#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for utils module."""
import os
import shutil
import math
import pytest
import logging
import numpy as np
from os_l3_publication.utils import get_constant, print_constant, create_logger, ellipsoid_radius
from os_l3_publication.config import load_configuration

class TestUtils:
    """Tests for `utils` module in `os_l3_publication`."""

    @classmethod
    def setup_class(cls):
        """
        Define the Class method SetUp.

        Raises
        ------
        OSError
            Failed to load the configuration json file.
        """
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

        cls.config_file = os.path.abspath(f"{cls.root_path}tests/test_data/default_config.json")
        cls.configuration = load_configuration(path=cls.config_file)

        cls.configuration['default_settings']['output_folder'] = (
            os.path.abspath(os.path.join(cls.root_path, "tests/temp_results")))

        cls.output_data_path = cls.configuration['default_settings']['output_folder']

        try:
            if os.path.exists(cls.output_data_path):
                shutil.rmtree(cls.output_data_path)
            os.mkdir(cls.output_data_path)
        except OSError:
            print(f"Creation of test data output directory {cls.output_data_path} failed")
            raise

    @classmethod
    def teardown_class(cls):
        """Define the Class method tearDown."""
        # delete test folder
        try:
            if os.path.exists(cls.output_data_path):
                shutil.rmtree(cls.output_data_path)
                print()
        except OSError:
            print("Deletion of the directory %s failed" % cls.output_data_path)
        else:
            print("Successfully deleted the directory %s" % cls.output_data_path)

    def setup_method(self, method):
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        print(f"Tearing down {method.__name__}")

    # Tests for constants:

    def test_get_constant(self):
        """Test that get_constant returns the correct value or raises AttributeError."""
        #  Known constant
        assert get_constant("standard_gravity_acceleration") == 9.80665
        # Unknown constant should raise
        with pytest.raises(AttributeError, match="Constant 'UNKNOWN_CONSTANT' not found"):
            get_constant("UNKNOWN_CONSTANT")

    def test_print_existing_global_constant(self, capsys):
        """Test that an existing constant prints correctly."""
        print_constant("earths_radius_iers")
        captured = capsys.readouterr()
        assert "earths_radius_iers = 6378136.6" in captured.out

    def test_print_nonexistent_global_constant(self, capsys):
        """Test that a nonexistent constant is handled gracefully."""
        print_constant("NON_EXISTENT")
        captured = capsys.readouterr()
        assert "constant 'NON_EXISTENT' not found." in captured.out

    # Tests for logger:

    def test_returns_logger_instance(self):
        logger = create_logger(self.configuration)
        assert isinstance(logger, logging.Logger)

    def test_logger_has_correct_level(self):
        self.configuration["optional_settings"]["logging_level"] = "DEBUG"
        logger = create_logger(self.configuration)
        assert logger.level == logging.DEBUG

    def test_logger_handlers(self):
        logger = create_logger(self.configuration)
        # should have 2 handlers: file + console
        handler_types = {type(h) for h in logger.handlers}
        assert logging.FileHandler in handler_types
        assert logging.StreamHandler in handler_types

    def test_duplicate_call_does_not_duplicate_handlers(self):
        logger1 = create_logger(self.configuration)
        logger2 = create_logger(self.configuration)  # call twice
        # should still have only 2 handlers, not duplicated
        assert len(logger2.handlers) == 2

    def test_logger_writes_to_file(self):
        logger = create_logger(self.configuration)
        test_message = "Hello test log!"
        logger.info(test_message)

        logfile = os.path.join(self.output_data_path , "os_l3_logfile.log")
        assert os.path.exists(logfile), "Logfile should be created"
        f = open(logfile)
        assert test_message in f.read()

    # Tests for ellipsoid radius:

    def test_returns_float(self):
        r = ellipsoid_radius(0.0)
        assert isinstance(r, float)

    def test_equator_radius_equals_a(self):
        a = get_constant("earths_radius_iers")
        r = ellipsoid_radius(0.0)  # latitude = 0 rad
        assert math.isclose(r, a, rel_tol=1e-12)

    def test_pole_radius_equals_b(self):
        a = get_constant("earths_radius_iers")
        f = get_constant("earths_flattening_iers")
        b = a * (1 - f)
        r = ellipsoid_radius(math.pi / 2)  # latitude = 90°
        assert math.isclose(r, b, rel_tol=1e-12)

    def test_symmetry_about_equator(self):
        lat = math.radians(30)
        r1 = ellipsoid_radius(lat)
        r2 = ellipsoid_radius(-lat)
        assert math.isclose(r1, r2, rel_tol=1e-12)

    def test_radius_within_bounds(self):
        a = get_constant("earths_radius_iers")
        f = get_constant("earths_flattening_iers")
        b = a * (1 - f)

        for lat in np.linspace(-math.pi / 2, math.pi / 2, 20):
            r = ellipsoid_radius(lat)
            assert b <= r <= a



