#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for utils module  in `geogravL3` package."""
import os
import shutil
import math
import datetime as dt
import pytest
import logging

import numpy as np

from geogravl3.config.json_config import load_json_configuration
from geogravl3.io.readers import read_mask
from geogravl3.utils.utils import (get_constant,
                                   create_logger, ellipsoid_radius,
                                   create_test_logger, periodic_lon_index, spherical_distance)
from geogravl3.utils.date_utils import (datetime_to_date_float, date_float_to_datetime,
                                        datetime_from_nc_time, dates_to_days_since_ref,
                                        reference_period_2_datetime, )
from geogravl3.utils.grid_utils import standardize_lat_lon_grid, land_ocean_mask_buffer, global_weighted_sum
from geogravl3.datamodels.grids import Grid2DObject, Grid3DObject
from .. import path_testdata, path_temp_results, path_resources
from geogravl3.processing.global_constants import constants as C


class TestUtils:
    """Tests for `utils` module in `geogravL3`."""

    @classmethod
    def setup_class(cls):
        """
        Define the Class method SetUp.

        Raises
        ------
        OSError
            Failed to load the configuration json file.
        """
        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_json_configuration(path=cls.config_file)

        cls.configuration['mandatory_settings']['output_folder'] = path_temp_results
        cls.output_data_path = cls.configuration['mandatory_settings']['output_folder']
        cls.loglevel = cls.configuration['optional_settings']['logging_level']
        cls.logger = create_test_logger()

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
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    # Tests for constants:

    def test_get_constant(self):
        """Test that get_constant returns the correct value or raises AttributeError."""
        #  Known constant
        assert get_constant("standard_gravity_acceleration") == 9.80665
        # Unknown constant should raise
        with pytest.raises(AttributeError, match="Constant 'UNKNOWN_CONSTANT' not found"):
            get_constant("UNKNOWN_CONSTANT")

    # Tests for logger:

    def test_returns_logger_instance(self):
        """Test that the create_logger function returns a logger instance."""
        logger = create_logger(self.output_data_path, self.loglevel)
        assert isinstance(logger, logging.Logger)
        test_logger = create_test_logger()
        assert isinstance(test_logger, logging.Logger)

    def test_logger_has_correct_level(self):
        """Test that the logger has the correct level set."""
        logger = create_logger(self.output_data_path, "DEBUG")
        assert logger.level == logging.DEBUG

    def test_logger_handlers(self):
        """Test that the logger has 2 handlers: file and console."""
        logger = create_logger(self.output_data_path, self.loglevel)
        # should have 2 handlers: file + console
        handler_types = {type(h) for h in logger.handlers}
        assert logging.FileHandler in handler_types
        assert logging.StreamHandler in handler_types

    def test_duplicate_call_does_not_duplicate_handlers(self):
        """Test that calling create_logger twice does not duplicate handlers."""
        logger1 = create_logger(self.output_data_path, self.loglevel)  # noqa: F841
        logger2 = create_logger(self.output_data_path, self.loglevel)  # call twice
        # should still have only 2 handlers, not duplicated
        assert len(logger2.handlers) == 2

    def test_logger_writes_to_file(self):
        """Test that the logger writes to the correct file."""
        logger = create_logger(self.output_data_path, self.loglevel)
        test_message = "Hello test log!"
        logger.info(test_message)

        logfile = os.path.join(self.output_data_path, "geogravl3_logfile.log")
        assert os.path.exists(logfile), "Logfile should be created"
        f = open(logfile)
        assert test_message in f.read()

    def test_logger_writes_to_file_multiple_calls(self):
        """Test that the logger writes to the correct file."""
        logger = create_logger(self.output_data_path, self.loglevel)
        test_logger = create_test_logger()
        test_logger.info('Message for test logger')

        test_message = "Hello test log!"
        logger.info(test_message)

        logfile = os.path.join(self.output_data_path, "geogravl3_logfile.log")
        assert os.path.exists(logfile), "Logfile should be created"
        f = open(logfile)
        assert test_message in f.read()

    # Tests for ellipsoid radius:

    def test_returns_float(self):
        """Test that the ellipsoid radius function returns a float."""
        r = ellipsoid_radius(0.0)
        assert isinstance(r, float)

    def test_symmetry_about_equator(self):
        """Test that the ellipsoid radius is symmetric about the equator."""
        lat = math.radians(30)
        r1 = ellipsoid_radius(lat)
        r2 = ellipsoid_radius(-lat)
        assert math.isclose(r1, r2, rel_tol=1e-12)

    def test_radius_within_bounds(self):
        """Test the ellipsoid radius computed at various latitudes.

        Should lie within the expected range defined by the semi-major axis (a) and semi-minor axis (b) of
        the Earth, given its radius and flattening constants.

        Parameters
        ----------
        self : TestCase
            An instance of the test case class.

        Raises
        ------
        AssertionError
            If the computed ellipsoid radius at any latitude is not between the
            semi-minor axis (b) and semi-major axis (a).
        """
        a = get_constant("earths_radius_iers")
        f = get_constant("earths_flattening_iers")
        b = a * (1 - f)

        for lat in np.linspace(-math.pi / 2, math.pi / 2, 20):
            r = ellipsoid_radius(lat)
            assert b <= r <= a

    def test_radius_at_pole_equator(self):
        # assert that ellipsoid radius at pola and equator are equal to mayor and minor axis
        a = get_constant("earths_radius_iers")
        f = get_constant("earths_flattening_iers")
        b = a * (1 - f)

        r_equator = ellipsoid_radius(0)
        assert r_equator == a

        r_pole = ellipsoid_radius(90 * get_constant('deg_2_rad'))
        assert r_pole == b

    # ---------- datetime_to_date_float ----------
    def test_datetime_to_date_float_single(self):
        """Test that a single datetime.date is converted to the correct decimal year float."""
        d = dt.date(2025, 7, 1)
        result = datetime_to_date_float(d)
        assert abs(result - 2025.5) < 0.01

    def test_datetime_to_date_float_list(self):
        """Test that a list of datetime.date objects is converted to a NumPy array of floats."""
        dates = [dt.date(2025, 1, 1), dt.date(2025, 12, 31)]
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

    # ------------------------------------------------------------------
    # Grid standardization tests
    # ------------------------------------------------------------------

    def test_standardize_lon_lat_only(self):
        """Standardize only lon/lat arrays without grid."""
        lons = np.array([0, 90, 180, 270])
        lats = np.array([90, 0, -90])

        lons_fixed, lats_fixed = standardize_lat_lon_grid(
            logger=self.logger,
            longitudes=lons,
            latitudes=lats,
            target_lon_format="[-180, 180]",
            target_lat_order="ascending"
        )

        assert np.allclose(lons_fixed, [-180, -90, 0, 90])
        assert np.allclose(lats_fixed, [-90, 0, 90])

    def test_standardize_with_grid2d_object(self):
        """Standardize a Grid2DObject and return Grid2DObject."""
        lons = np.array([0, 90, 180, 270])
        lats = np.array([90, 0, -90])
        grid = np.arange(12).reshape(3, 4)

        g2d = Grid2DObject(logger=self.logger, grid=grid, lon=lons, lat=lats)
        g2d_fixed = standardize_lat_lon_grid(
            logger=self.logger,
            longitudes=g2d.lon,
            latitudes=g2d.lat,
            grid=g2d,
            target_lon_format="[-180, 180]",
            target_lat_order="ascending"
        )

        # must return same type
        assert isinstance(g2d_fixed, Grid2DObject)
        # coordinates fixed
        assert np.allclose(g2d_fixed.lon, [-180, -90, 0, 90])
        assert np.allclose(g2d_fixed.lat, [-90, 0, 90])

        # expected grid: flipped in latitude, reordered in longitude
        expected = np.flip(grid, axis=0)[:, [2, 3, 0, 1]]
        assert np.allclose(g2d_fixed.grid, expected)

    def test_standardize_with_grid3d_object(self):
        """Standardize a Grid3DObject and return Grid3DObject (dates preserved)."""
        lons = np.array([0, 90, 180, 270])
        lats = np.array([90, 0, -90])
        dates = np.array(["2000-01-01", "2000-01-02"], dtype="datetime64[D]")
        grid = np.arange(24).reshape(2, 3, 4)

        g3d = Grid3DObject(logger=self.logger, grid=grid, dates=dates, lon=lons, lat=lats)
        g3d_fixed = standardize_lat_lon_grid(
            logger=self.logger,
            longitudes=g3d.lon,
            latitudes=g3d.lat,
            grid=g3d,
            target_lon_format="[-180, 180]",
            target_lat_order="ascending"
        )

        # must return same type
        assert isinstance(g3d_fixed, Grid3DObject)
        # coordinates fixed
        assert np.allclose(g3d_fixed.lon, [-180, -90, 0, 90])
        assert np.allclose(g3d_fixed.lat, [-90, 0, 90])
        # dates unchanged
        assert np.array_equal(g3d_fixed.dates, dates)

        # expected grid: flipped in latitude, reordered in longitude
        expected = np.flip(grid, axis=1)[:, :, [2, 3, 0, 1]]
        assert np.allclose(g3d_fixed.grid, expected)

    def test_invalid_lon_format_raises(self):
        """Invalid longitude format should raise ValueError."""
        lons = np.array([0, 90, 180])
        lats = np.array([-90, 0, 90])
        with pytest.raises(ValueError):
            standardize_lat_lon_grid(logger=self.logger,
                                     longitudes=lons,
                                     latitudes=lats,
                                     target_lon_format="[100,200]")

    def test_datetime_from_nc_time(self):
        """Test the function to transform the time in nc file to datetime."""
        # Test 'days since'
        time_value = 0
        time_attributes = {'units': 'days since 2000-1-1 00:00:00'}
        date = (datetime_from_nc_time(logger=self.logger, time_values=time_value, time_attributes=time_attributes))
        assert date == dt.date(2000, 1, 1)

        time_value = [10, 20]
        date = (datetime_from_nc_time(logger=self.logger, time_values=time_value, time_attributes=time_attributes))
        assert date[0] == dt.date(2000, 1, 11)
        assert date[1] == dt.date(2000, 1, 21)

        # Test 'day as '
        time_value = 20000101
        time_attributes = {'units': 'day as %Y%m%d.%f'}
        date = (datetime_from_nc_time(logger=self.logger, time_values=time_value, time_attributes=time_attributes))
        assert date == dt.date(2000, 1, 1)

        time_value = np.array([20000131, 20100503])
        date = (datetime_from_nc_time(logger=self.logger, time_values=time_value, time_attributes=time_attributes))
        assert date[0] == dt.date(2000, 1, 31)
        assert date[1] == dt.date(2010, 5, 3)

        # Test ValueError
        time_attributes = {'units': 'seconds since 2000-1-1 00:00:00'}
        time_value = 100
        with pytest.raises(ValueError):
            (datetime_from_nc_time(logger=self.logger, time_values=time_value, time_attributes=time_attributes))

    def test_dates_to_days_since_ref(self):
        """Test conversion of dates to days since reference date."""
        dates = [dt.date(2002, 4, 19), dt.date(2002, 4, 20)]
        result = dates_to_days_since_ref(dates)
        assert np.allclose(result, np.array([1, 2]))

    def test_mask_buffer(self):
        """
        Test the mask_buffer
        Assert the correct ValueError raising
        Assert that buffer=0 returns input mask
        Assert that with buffer of 250km the Black Sea is closed
        """
        lo_mask_file = os.path.join(path_resources, "masks",
                                    "Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc")
        lo_mask = read_mask(logger=self.logger, file_name=lo_mask_file)

        with pytest.raises(ValueError):
            land_ocean_mask_buffer(logger=create_test_logger(), lo_mask=lo_mask.copy(), buffer=-100)

        lo_mask_buffer0 = land_ocean_mask_buffer(logger=create_test_logger(),
                                                 lo_mask=lo_mask.copy(), buffer=0)
        assert np.allclose(lo_mask.grid, lo_mask_buffer0.grid)

        lo_mask_buffer250 = land_ocean_mask_buffer(logger=create_test_logger(),
                                                   lo_mask=lo_mask.copy(), buffer=250)
        mask_black_sea = lo_mask_buffer250.grid[40:51, 27:42]
        assert np.all(mask_black_sea)
        assert ~np.all(lo_mask.grid[40:51, 27:42])

    def test_global_weighted_sum(self):
        grid2D = Grid2DObject(logger=self.logger,
                              grid=np.ones((180, 360)),
                              lon=np.arange(0.5, 360, 1),
                              lat=np.arange(89.5, -90, -1))
        global_sum = global_weighted_sum(grid2D)

        global_area = 4 * np.pi * get_constant('earths_radius_iers') ** 2
        assert global_sum == global_area

    def test_reference_period_2_datetime(self):

        ref_string = '2002/04'
        ref_period = reference_period_2_datetime(ref_string)
        assert len(ref_period) == 1
        assert ref_period[0] == dt.date(2002, 4, 15)

        ref_string = '2002/04-2020/09'
        ref_period = reference_period_2_datetime(ref_string)
        assert len(ref_period) == 2
        assert ref_period[0] == dt.date(2002, 4, 15)
        assert ref_period[1] == dt.date(2020, 9, 15)

        ref_string = '2002-04'
        ref_period = reference_period_2_datetime(ref_string)
        assert ref_period is None

    def test_periodic_wrap_behaviour_matches_global_flag(self):
        """_periodic_lon_index wraps only when is_global=True; else returns in-range i or None."""
        nlon = 8

        # Regional (not global): return i if in [0, nlon-1], else None
        assert periodic_lon_index(0, nlon, is_global=False) == 0
        assert periodic_lon_index(nlon - 1, nlon, is_global=False) == nlon - 1
        assert periodic_lon_index(-1, nlon, is_global=False) is None
        assert periodic_lon_index(nlon, nlon, is_global=False) is None
        assert periodic_lon_index(nlon + 1, nlon, is_global=False) is None
        # Global: wrap modulo nlon
        assert periodic_lon_index(0, nlon, is_global=True) == 0
        assert periodic_lon_index(nlon, nlon, is_global=True) == 0
        assert periodic_lon_index(nlon + 1, nlon, is_global=True) == 1
        assert periodic_lon_index(-1, nlon, is_global=True) == nlon - 1

    def test_spherical_distance_si_units_and_angles(self):
        """
        spherical_distance works in meters (SI):
        - zero separation -> 0 m and cos(angle)=1
        - 180° separation -> pi*R and cos(angle)=-1
        - symmetric in (p1, p2)
        """
        Rm = C.earths_radius_iers  # meters
        # Same point
        d0, cos0 = spherical_distance(0.0, 0.0, 0.0, 0.0, Rm)
        assert np.isclose(d0, 0.0, atol=1e-9)
        assert np.isclose(cos0, 1.0, atol=1e-12)
        # Antipodes on equator (0°,0°) to (0°,180°)
        d180, cos180 = spherical_distance(0.0, 0.0, 0.0, 180.0, Rm)
        assert np.isclose(d180, np.pi * Rm, rtol=1e-12, atol=0.0)
        assert np.isclose(cos180, -1.0, atol=1e-12)
        # Symmetry: swap endpoints
        d_swap, cos_swap = spherical_distance(0.0, 180.0, 0.0, 0.0, Rm)
        assert np.isclose(d_swap, d180, rtol=0.0, atol=1e-12)
        assert np.isclose(cos_swap, cos180, atol=1e-12)
        # Great-circle at 90° central angle: (0°,0°) to (90°,0°) => distance = (pi/2)*R
        d90, cos90 = spherical_distance(0.0, 0.0, 90.0, 0.0, Rm)
        assert np.isclose(d90, 0.5 * np.pi * Rm, rtol=1e-12, atol=0.0)
        assert np.isclose(cos90, 0.0, atol=1e-12)
