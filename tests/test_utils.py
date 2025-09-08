#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for utils module."""

import datetime as dt
import numpy as np
import pytest
from os_l3_publication.utils import get_constant, print_constant, datetime_to_date_float, date_float_to_datetime, \
    standardize_lat_lon_grid, datetime_from_nc_time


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

    # ---------- datetime_to_date_float ----------
    def test_datetime_to_date_float_single(self):
        """Test that a single datetime.date is converted to the correct decimal year float."""
        d = dt.date(2025, 7, 1)
        result = datetime_to_date_float(d)
        assert abs(result - 2025.5) < 0.01

    def test_datetime_to_date_float_list(self):
        """Test that a list of datetime.date objects is converted to a NumPy array of floats."""
        dates = [dt.date(2025, 1, 1), datetime.date(2025, 12, 31)]
        result = datetime_to_date_float(dates)
        assert isinstance(result, np.ndarray)
        assert result.shape == (2,)
        assert abs(result[0] - 2025.0) < 1e-6
        assert abs(result[1] - 2025.997) < 0.01

    # ---------- date_float_to_datetime ----------
    def test_date_float_to_datetime_single(self):
        """Test that a single float in decimal year format converts back to a datetime.date."""
        f = 2025.5
        result = date_float_to_datetime(f)
        assert isinstance(result, dt.date)
        assert result.year == 2025

    def test_date_float_to_datetime_list(self):
        """Test that a list of floats converts back to a NumPy array of datetime.date objects."""
        floats = [2025.0, 2025.997]
        result = date_float_to_datetime(floats)
        assert isinstance(result, np.ndarray)
        assert all(isinstance(d, dt.date) for d in result)
        assert result[0] == dt.date(2025, 1, 1)

    def test_date_float_to_datetime_roundtrip(self):
        """Test round-trip conversion: date → float → date returns the original date (including leap years)."""
        d = dt.date(2024, 2, 29)  # leap year case
        f = datetime_to_date_float(d)
        d2 = date_float_to_datetime(f)
        assert d2 == d

    def test_date_float_to_datetime_out_of_range(self):
        """Test that an excessively large float raises a ValueError when converting to datetime.date."""
        with pytest.raises(ValueError):
            date_float_to_datetime(99999.5)

    # ---------- standardize_lat_lon_grid ----------
    def test_standardize_lon_lat_to_minus180_180(self):
        """Test that longitudes are wrapped into [-180, 180] and latitudes are flipped to ascending order."""
        lons = np.array([0, 90, 180, 270, 360])
        lats = np.array([90, 60, 30, 0, -30, -60, -90])  # descending
        lon_fixed, lat_fixed = standardize_lat_lon_grid(
            lons, lats,
            target_lon_format="[-180, 180]",
            target_lat_order="ascending"
        )
        assert np.all((lon_fixed >= -180) & (lon_fixed <= 180))
        assert lat_fixed[0] < lat_fixed[-1]  # ascending

    def test_standardize_lon_lat_to_0_360(self):
        """Test that longitudes are wrapped into [0, 360] and latitudes are flipped to descending order."""
        lons = np.array([-180, -90, 0, 90, 180])
        lats = np.array([-90, -60, -30, 0, 30, 60, 90])  # ascending
        lon_fixed, lat_fixed = standardize_lat_lon_grid(
            lons, lats,
            target_lon_format="[0, 360]",
            target_lat_order="descending"
        )
        assert np.all((lon_fixed >= 0) & (lon_fixed <= 360))
        assert lat_fixed[0] > lat_fixed[-1]  # descending

    def test_standardize_lon_lat_invalid_format(self):
        """Test that an invalid longitude format string raises a ValueError."""
        lons = np.array([0, 90, 180])
        lats = np.array([-90, 0, 90])
        with pytest.raises(ValueError):
            standardize_lat_lon_grid(lons, lats, target_lon_format="[100,200]")


    def test_datetime_from_nc_time(self):
        """ Test the function to transform the time in nc file to datetime """

        # Test 'days since'
        time_value = 0
        time_attributes = {'units': 'days since 2000-1-1 00:00:00'}
        date = (datetime_from_nc_time(time_value, time_attributes))
        assert date == dt.date(2000,1,1)

        time_value = [10, 20]
        date = (datetime_from_nc_time(time_value, time_attributes))
        assert date[0] == dt.date(2000,1,11)
        assert date[1] == dt.date(2000, 1, 21)

        # Test 'day as '
        time_value = 20000101
        time_attributes = {'units': 'day as %Y%m%d.%f'}
        date = (datetime_from_nc_time(time_value, time_attributes))
        assert date == dt.date(2000, 1, 1)

        time_value = np.array([20000131, 20100503])
        date = (datetime_from_nc_time(time_value, time_attributes))
        assert date[0] == dt.date(2000, 1, 31)
        assert date[1] == dt.date(2010, 5, 3)

        # Test ValueError
        time_attributes = {'units': 'seconds since 2000-1-1 00:00:00'}
        time_value = 100
        with pytest.raises(ValueError):
            date = (datetime_from_nc_time(time_value, time_attributes))


