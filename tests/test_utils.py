#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for utils module."""


import pytest
from os_l3_publication.utils import get_constant,print_constant

class TestUtils:
    """Tests for `utils` module in `os_l3_publication`."""

    @classmethod
    def setup_class(cls):
        print("Setting up TestUtils class")

    @classmethod
    def teardown_class(cls):
        print("Tearing down TestUtils class")

    def setup_method(self, method):
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        print(f"Tearing down {method.__name__}")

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



