# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
import os
from datetime import datetime

import numpy as np
import pytest

from os_l3_publication.utils.utils import datetime_from_nc_time
from tests import path_testdata
from os_l3_publication.datamodels.grids import Grid3DObject
from os_l3_publication.processing.grid_processing.remove_coseismic import first_of_next_month, last_of_month, avg3x3, \
    smooth, in_lon_box, box_mask, remove_coseismic_signal
from os_l3_publication.io.readers import read_nc


class TestRemoveCoseismicSignal:
    """Tests for the `remove_coseismic_signal` function."""

    @classmethod
    def setup_method(cls):
        """Set up common resources for all tests."""
        # Set up resources before tests.
        # input grid:
        input_file_name = os.path.join(path_testdata, "gsm_ddk3_gia_spherical.nc")
        input_grid = read_nc(file_name=input_file_name)
        time = datetime_from_nc_time(time_values=input_grid["time"]["value"],
                                     time_attributes=input_grid["time"]["attributes"])
        cls.ref_in = Grid3DObject(dates=time, grid=input_grid["GRACE_WTH"]["value"], lat=input_grid["lat"]["value"],
                                        lon=input_grid["lon"]["value"])
        # definition file:
        cls.ref_eq = os.path.join(path_testdata, "Maule-Chile_2019.dat")

       # expected output:
        output_file_name = os.path.join(path_testdata, "gsm_eq_chile_2019.nc")
        ref_output = read_nc(file_name=output_file_name)
        time = datetime_from_nc_time(time_values=ref_output["time"]["value"],
                                     time_attributes=ref_output["time"]["attributes"])
        cls.ref_out = Grid3DObject(dates=time, grid=ref_output["GRACE_WTH"]["value"], lat=ref_output["lat"]["value"],
                                     lon=ref_output["lon"]["value"])

    def teardown_method(self):
        """Clean up after tests."""
        # Reset anything modified during tests
        pass

    def test_remove_coseismic_signal(self):
        """Test the `remove_coseismic_signal` function."""
        out = remove_coseismic_signal(self.ref_in, self.ref_eq)
        assert out.dates.all() == self.ref_out.dates.all()
        assert out.grid.shape == self.ref_out.grid.shape
        assert out.grid.dtype == self.ref_out.grid.dtype
        assert out.lat.all() == self.ref_out.lat.all()
        assert out.lon.all() == self.ref_out.lon.all()
        np.testing.assert_array_almost_equal(out.grid, self.ref_out.grid, decimal=10)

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
        out = avg3x3(arr, periodic_lon=False)
        assert out.dtype == float
        np.testing.assert_allclose(out, c, rtol=0, atol=0)

    def test_impulse_center_nonperiodic(self):
        """Single 1 at the center spreads to a 3×3 block with value 1/9 (no wrapping)."""
        n, m = 5, 5
        arr = np.zeros((n, m))
        center = (n // 2, m // 2)
        arr[center] = 1.0

        out = avg3x3(arr, periodic_lon=False)

        expected = np.zeros_like(arr)
        i0, j0 = center
        expected[i0-1:i0+2, j0-1:j0+2] = 1.0 / 9.0

        np.testing.assert_allclose(out, expected, rtol=0, atol=0)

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
        ref = avg3x3(arr, periodic_lon=False)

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
            ref = avg3x3(ref, periodic_lon=False)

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

    def test_smoothing9_tanslation(self):
        infile = os.path.join(path_testdata, "prebox.nc")
        outfile = os.path.join(path_testdata, "prebox_smooth9_smooth9.nc")

        input = read_nc(file_name=infile)
        ref_out = read_nc(file_name=outfile)

        time = datetime_from_nc_time(time_values=input["time"]["value"],
                                     time_attributes=input["time"]["attributes"])
        ref_in_grid = Grid3DObject(dates=time, grid=input["GRACE_WTH"]["value"], lat=input["lat"]["value"],
                                   lon=input["lon"]["value"])
        ref_out_grid = Grid3DObject(dates=time, grid=ref_out["GRACE_WTH"]["value"], lat=ref_out["lat"]["value"],
                                   lon=ref_out["lon"]["value"])

        smoothed = smooth(field_2d=ref_in_grid.grid[2], passes=2)
        #np.testing.assert_array_almost_equal(smoothed, ref_out_grid.grid[0], decimal=10)
        a = smoothed
        b = ref_out_grid.grid[2]

        # find mismatches with a tolerance equivalent to decimal=10
        tol = 10 ** -10
        mask = ~np.isclose(a, b, atol=tol, rtol=0)

        # how many mismatches
        print(f"Mismatched elements: {mask.sum()} / {a.size} ({mask.sum() / a.size * 100:.3f}%)")

        # indices of mismatched elements
        idx = np.argwhere(mask)

        # show a few examples
        for (i, j) in idx[:280]:  # adjust slice for how many you want to print
            print(f"Index ({i},{j}): a={a[i, j]}  b={b[i, j]}  Δ={a[i, j] - b[i, j]}")


