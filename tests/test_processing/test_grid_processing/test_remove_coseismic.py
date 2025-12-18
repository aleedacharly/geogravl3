# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `remove_coseismic` module."""

import os
import pytest

import numpy as np

from geogravl3.utils.date_utils import datetime_from_nc_time
from geogravl3.utils.utils import create_test_logger
from tests import path_testdata, path_resources
from geogravl3.datamodels.grids import Grid3DObject
from geogravl3.processing.grid_processing.remove_coseismic import first_of_next_month, last_of_month, smooth9, \
    smooth, in_lon_box, box_mask, remove_coseismic_signal, get_eq_filenames
from geogravl3.io.readers import read_nc


class TestRemoveCoseismicSignal:
    """Tests for the `remove_coseismic_signal` function."""

    @classmethod
    def setup_method(cls):
        """Set up common resources for all tests."""
        # Set up resources before tests.
        # input grid:
        cls.logger = create_test_logger()
        input_file_name = os.path.join(path_testdata, 'processing_testdata', "gsm_ddk3_gia_spherical_fulltimeseries.nc")
        input_grid = read_nc(file_name=input_file_name)
        time = datetime_from_nc_time(logger=cls.logger,
                                     time_values=input_grid["time"]["value"],
                                     time_attributes=input_grid["time"]["attributes"])
        cls.ref_in = Grid3DObject(logger=cls.logger, dates=time, grid=input_grid["GRACE_WTH"]["value"],
                                  lat=input_grid["lat"]["value"],
                                  lon=input_grid["lon"]["value"])
        # definition file:
        cls.ref_eq = os.path.join(path_testdata, 'processing_testdata', "Maule-Chile_2019.dat")

        # expected output:
        output_file_name = os.path.join(path_testdata, 'processing_testdata', "gsm_eq_chile_2019.nc")
        ref_output = read_nc(file_name=output_file_name)
        time = datetime_from_nc_time(logger=cls.logger,
                                     time_values=ref_output["time"]["value"],
                                     time_attributes=ref_output["time"]["attributes"])
        cls.ref_out = Grid3DObject(logger=cls.logger, dates=time, grid=ref_output["GRACE_WTH"]["value"],
                                   lat=ref_output["lat"]["value"],
                                   lon=ref_output["lon"]["value"])

    def teardown_method(self):
        """Clean up after tests."""
        # Reset anything modified during tests
        pass

    def test_remove_coseismic_signal(self):
        """Test the `remove_coseismic_signal` function."""
        out = remove_coseismic_signal(self.logger, self.ref_in, self.ref_eq)
        assert out.dates.all() == self.ref_out.dates.all()
        assert out.grid.shape == self.ref_out.grid.shape
        assert out.grid.dtype == self.ref_out.grid.dtype
        assert out.lat.all() == self.ref_out.lat.all()
        assert out.lon.all() == self.ref_out.lon.all()
        np.testing.assert_array_almost_equal(out.grid, self.ref_out.grid, decimal=8)

    def test_first_of_next_month(self):
        """
        Test the `first_of_next_month` function.
        Validates multiple scenarios:
        1. Non-December months should increment the month correctly.
        2. December rolls over to January of the following year.
        3. Handle edge case input if needed.
        """
        # Case 1: Typical month (e.g., March -> April of same year)
        assert first_of_next_month(2025, 3) == (2025, 4, 1)

        # Case 2: December to January (Year Increment)
        assert first_of_next_month(2025, 12) == (2026, 1, 1)

        # Case 3: Invalid input (like month 13 or zero)
        # Depending on the design, may return ValueError, or you can decide appropriate behavior
        with pytest.raises(ValueError):
            first_of_next_month(2025, 0)

        with pytest.raises(ValueError):
            first_of_next_month(2025, 13)

    def test_last_of_month(self):
        """
        Test the `last_of_month` function.
        Validates multiple scenarios:
        1. Correct last days for regular months.
        2. Leap year February handling.
        3. Invalid month input raises ValueError.
        """
        # Case 1: Regular months
        assert last_of_month(2025, 1) == (2025, 1, 31)  # January
        assert last_of_month(2025, 4) == (2025, 4, 30)  # April

        # Case 2: Leap year February
        assert last_of_month(2024, 2) == (2024, 2, 29)  # Leap year
        assert last_of_month(2025, 2) == (2025, 2, 28)  # Non-leap year

        # Case 3: Invalid month input
        with pytest.raises(ValueError):
            last_of_month(2025, 0)  # Invalid month
        with pytest.raises(ValueError):
            last_of_month(2025, 13)  # Invalid month

    @pytest.mark.parametrize("shape", [(3, 3), (5, 7), (10, 10)])
    def test_constant_field_is_fixed_point(self, shape):
        """A constant field should be unchanged by the 3×3 mean (both edge modes)."""
        c = 4.2
        arr = np.full(shape, c)
        out = smooth9(arr)
        assert out.dtype == float
        np.testing.assert_allclose(out, c, rtol=0, atol=0)

    @pytest.mark.parametrize("shape", [(3, 3), (5, 7), (12, 8)])
    @pytest.mark.parametrize("passes", [0, 1, 2, 5])
    def test_smooth_constant_field_is_fixed_point(self, shape, passes):
        """Constant fields remain constant for any number of passes (0 treated as 1)."""
        c = 3.14
        arr = np.full(shape, c)
        out = smooth(arr, passes=passes)
        assert out.shape == arr.shape
        assert out.dtype == float
        np.testing.assert_allclose(out, c, rtol=0, atol=0)

    def test_zero_and_negative_passes_behave_like_one(self):
        """passes <= 0 must run exactly one 3x3 smoothing pass."""
        rng = np.random.default_rng(42)
        arr = rng.normal(size=(6, 9))
        ref = smooth9(arr)

        out0 = smooth(arr, passes=0)
        outn = smooth(arr, passes=-3)

        np.testing.assert_allclose(out0, ref)
        np.testing.assert_allclose(outn, ref)

    @pytest.mark.parametrize("passes", [1, 2, 3])
    def test_equivalence_to_repeated_avg3x3(self, passes):
        """smooth() equals applying avg3x3 with periodic_lon=True 'passes' times."""
        rng = np.random.default_rng(123)
        arr = rng.random((7, 5))  # non-square to catch indexing issues

        # Manual reference: repeated avg3x3 with periodic wrap in x
        ref = np.asarray(arr, dtype=float)
        for _ in range(passes):
            ref = smooth9(ref)

        out = smooth(arr, passes=passes)
        np.testing.assert_allclose(out, ref, rtol=0, atol=0)

    def test_input_array_is_not_modified(self):
        """Ensure smooth() does not mutate its input array."""
        rng = np.random.default_rng(7)
        arr = rng.uniform(size=(4, 6))
        arr_copy = arr.copy()
        _ = smooth(arr, passes=2)
        np.testing.assert_array_equal(arr, arr_copy)  # exact equality

    def test_basic_interval_no_wrap(self):
        """Simple inclusive range with lon1 < lon2."""
        lons = np.array([0, 10, 30, 50, 350])
        mask = in_lon_box(lons, 10, 40)
        expected = np.array([False, True, True, False, False])
        np.testing.assert_array_equal(mask, expected)

    def test_wrap_around_interval(self):
        """Range that wraps around 360° (e.g. 350–10)."""
        lons = np.array([345, 350, 0, 5, 15, 180])
        mask = in_lon_box(lons, 350, 10)
        expected = np.array([False, True, True, True, False, False])
        np.testing.assert_array_equal(mask, expected)

    def test_shape_and_dtype(self):
        lat = np.array([-30, 0, 30], dtype=float)
        lon = np.array([0, 10, 20, 350], dtype=float)

        m = box_mask(lat, lon, lat1=-10, lat2=10, lon1=5, lon2=15)
        assert m.shape == (lat.size, lon.size)
        assert m.dtype == float
        # only 0.0 or 1.0
        assert set(np.unique(m)).issubset({0.0, 1.0})

    def test_no_wrap_basic_selection(self):
        """
        Simple inclusive box: lat in [-15, 15], lon in [5, 15].
        Only (lat=0, lon=10) should be inside.
        """
        lat = np.array([-30, 0, 30], dtype=float)
        lon = np.array([0, 10, 20], dtype=float)

        m = box_mask(lat, lon, lat1=-15, lat2=15, lon1=5, lon2=15)

        expected = np.zeros((3, 3), dtype=float)
        expected[1, 1] = 1.0  # lat=0, lon=10
        np.testing.assert_array_equal(m, expected)

    def test_boundaries_inclusive(self):
        """Exact lat/lon endpoints are included."""
        lat = np.array([-10, 0, 10], dtype=float)
        lon = np.array([0, 10, 20], dtype=float)

        m = box_mask(lat, lon, lat1=-10, lat2=10, lon1=0, lon2=20)
        np.testing.assert_array_equal(m, np.ones((3, 3), dtype=float))

    def test_lat_order_swapped(self):
        """
        Passing lat1 > lat2 should still work (function sorts them).
        Here we select only the middle latitude row.
        """
        lat = np.array([-10, 0, 10], dtype=float)
        lon = np.array([0, 10, 20], dtype=float)

        m = box_mask(lat, lon, lat1=5, lat2=-5, lon1=0, lon2=20)

        expected = np.zeros((3, 3), dtype=float)
        expected[1, :] = 1.0  # only lat=0 row
        np.testing.assert_array_equal(m, expected)

    def test_wraparound_longitudes(self):
        """
        Wrap-around: lon in [350, 10] includes 350..360 and 0..10.
        With lat box selecting only the middle row, we get ones in columns 350, 0, 5.
        """
        lat = np.array([-10, 0, 10], dtype=float)
        lon = np.array([350, 0, 5, 15], dtype=float)

        m = box_mask(lat, lon, lat1=-1, lat2=1, lon1=350, lon2=10)

        expected = np.zeros((3, 4), dtype=float)
        expected[1, 0:3] = 1.0  # columns for 350, 0, 5
        np.testing.assert_array_equal(m, expected)

    def test_negative_longitudes_normalized_in_wrap(self):
        """
        Negative longitudes are normalized into [0, 360).
        Box [350, 10] should include -10 (==350), 0, 10, but not 15.
        """
        lat = np.array([0.0], dtype=float)
        lon = np.array([-10, 0, 10, 15], dtype=float)

        m = box_mask(lat, lon, lat1=-5, lat2=5, lon1=350, lon2=10)

        expected = np.array([[1.0, 1.0, 1.0, 0.0]])
        np.testing.assert_array_equal(m, expected)

    def test_smoothing9_translation(self):
        infile = os.path.join(path_testdata, 'processing_testdata', "prebox.nc")
        outfile = os.path.join(path_testdata, 'processing_testdata', "prebox_smooth9_smooth9.nc")

        input = read_nc(file_name=infile)
        ref_out = read_nc(file_name=outfile)

        time = datetime_from_nc_time(logger=self.logger,
                                     time_values=input["time"]["value"],
                                     time_attributes=input["time"]["attributes"])
        ref_in_grid = Grid3DObject(logger=self.logger, dates=time, grid=input["GRACE_WTH"]["value"],
                                   lat=input["lat"]["value"], lon=input["lon"]["value"])
        ref_out_grid = Grid3DObject(logger=self.logger, dates=time, grid=ref_out["GRACE_WTH"]["value"],
                                    lat=ref_out["lat"]["value"], lon=ref_out["lon"]["value"])

        for g in range(len(ref_in_grid.grid)):
            smoothed = smooth(field_2d=ref_in_grid.grid[g], passes=2)
            np.testing.assert_array_almost_equal(smoothed, ref_out_grid.grid[g], decimal=10)

    def test_eq_filenames(self):
        """
        Assert the correct filenames for given earthquake years
        """

        eq_years = ['2004']
        eq_filenames = get_eq_filenames(eq_years=eq_years)
        assert len(eq_filenames) == 1
        assert eq_filenames[0] == os.path.join(path_resources, 'earthquakes', 'Sumatra-Andaman_2004.dat')

        eq_years = ['2004', '2010', '2011', '2025']
        eq_filenames = get_eq_filenames(eq_years=eq_years)
        assert eq_filenames[0] == os.path.join(path_resources, 'earthquakes', 'Sumatra-Andaman_2004.dat')
        assert eq_filenames[1] == os.path.join(path_resources, 'earthquakes', 'Maule-Chile_2010.dat')
        assert eq_filenames[2] == os.path.join(path_resources, 'earthquakes', 'Tohoku-Oki_2011.dat')
        assert eq_filenames[3] == os.path.join(path_resources, 'earthquakes', 'Kamchatka_2025.dat')

        eq_years = None
        eq_filenames = get_eq_filenames(eq_years=eq_years)
        assert len(eq_filenames) == 0
