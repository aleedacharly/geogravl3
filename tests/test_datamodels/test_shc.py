#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `os_l3_publication.datamodels.shc` package."""

import datetime as dt
import numpy as np
import pytest

from os_l3_publication.datamodels.shc import SHObject


class TestSHObject:
    """Tests for `SHObject class` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestSHObject class")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestSHObject class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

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
