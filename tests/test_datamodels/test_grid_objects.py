#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `geogravl3.datamodels.gridobjects` package."""

import pytest
import datetime as dt

import numpy as np

import geogravl3.datamodels.grids as grids
from geogravl3.utils.utils import get_constant, create_test_logger


class TestGridObject:
    """Tests for `GridObjects class` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestGridObject class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestGridObject class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_same_coords(self):
        """
        Test the function same_coords of two grid objects.

        The function tests:
        - Correct shape of 2D grid against 2D grid.
        - Incorrect shape of 2D grid against 2D grid.
        - Correct shape but incorrect coordinates of 2D grid against 2D grid.
        - Correct shape of 2D grid against 3D grid.
        - Incorrect shape of 2D grid against 3D grid.
        - Correct shape but incorrect coordinates of 2D grid against 3D grid.

        """
        grid2D = grids.Grid2DObject(self.logger, np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        grid2D_same = grids.Grid2DObject(self.logger, 2 * np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        grid2D_notsameshape = grids.Grid2DObject(self.logger, 2 * np.ones((3, 4)),
                                                 np.arange(1, 5), np.arange(1, 4))
        grid2D_notsamecoordinates = grids.Grid2DObject(self.logger, 2 * np.ones((3, 4)),
                                                       np.arange(2, 6), np.arange(1, 4))

        grid3D_same = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)), np.arange(1, 6),
                                         np.arange(1, 4), np.arange(1, 3))
        grid3D_notsameshape = grids.Grid3DObject(self.logger, 2 * np.ones((5, 3, 4)), np.arange(1, 6),
                                                 np.arange(1, 5), np.arange(1, 4))
        grid3D_notsamecoordinates = grids.Grid3DObject(self.logger, 2 * np.ones((5, 3, 4)), np.arange(1, 6),
                                                       np.arange(2, 6), np.arange(1, 4))

        assert grid2D.same_coords(grid2D_same) is True
        assert grid2D.same_coords(grid2D_notsameshape) is False
        assert grid2D.same_coords(grid2D_notsamecoordinates) is False

        assert grid2D.same_coords(grid3D_same) is True
        assert grid2D.same_coords(grid3D_notsameshape) is False
        assert grid2D.same_coords(grid3D_notsamecoordinates) is False

    def test_nlat(self):
        """
        Test the function nlat of a grid object.

        The function tests:
        - Correct length of 2D grid lat
        - Correct length of 3D grid lat
        """
        grid2D = grids.Grid2DObject(self.logger, np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        assert grid2D.nlat == 2
        grid3D = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.nlat == 2

    def test_nlon(self):
        """
        Test the function nlon of a grid object.

        The function tests:
        - Correct length of 2D grid lon
        - Correct length of 3D grid lon
        """
        grid2D = grids.Grid2DObject(self.logger, np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        assert grid2D.nlon == 3
        grid3D = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.nlon == 3

    def test_shape(self):
        """
        Test the function shape of a grid object.

        The function tests:
        - Correct shape of 2D grid
        - Correct shape of 3D grid
        """
        grid2D = grids.Grid2DObject(self.logger, np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        assert grid2D.shape == (2, 3)
        grid3D = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.shape == (5, 2, 3)

    def test_same_time(self):
        """
        Test the function same_time of two grid3D objects.

        The function tests:
        - Correct time of 3D grid against 3D grid.
        - Incorrect time of 3D grid against 3D grid.

        """
        grid3D = grids.Grid3DObject(self.logger, np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_same = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                         np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_notsame = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                            np.arange(2, 7), np.arange(1, 4), np.arange(1, 3))

        assert grid3D.same_time(grid3D_same) is True
        assert grid3D.same_time(grid3D_notsame) is False

    def test_same_grid(self):
        """
       Test the function same_grid of two grid3D objects.

       The function tests:
       - Correct shape of 3D grid against 3D grid.
       - Incorrect shape of 3D grid against 3D grid.

       """
        grid3D = grids.Grid3DObject(self.logger, np.ones((5, 2, 3)), np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_same = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)), np.arange(1, 6),
                                         np.arange(1, 4), np.arange(1, 3))
        grid3D_notsameshape = grids.Grid3DObject(self.logger, 2 * np.ones((6, 3, 4)), np.arange(1, 7),
                                                 np.arange(1, 5), np.arange(1, 4))
        grid3D_notsamecoordiantes = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                                       np.arange(2, 7), np.arange(2, 5), np.arange(2, 4))

        assert grid3D.same_coords(grid3D_same) is True
        assert grid3D.same_coords(grid3D_notsameshape) is False
        assert grid3D.same_coords(grid3D_notsamecoordiantes) is False

    def test_ntime(self):
        """
        Test the function ntime of a grid3D object.

        The function tests:
        - Correct length of 3D grid time
        """
        grid3D = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.ntime == 5

    def test_init(self):
        """
        Test the init functions.

        The function tests:
        - Inconsistent shapes of grid, lon, and lat raises a 'ValueError'

        """
        with pytest.raises(ValueError):
            grids.Grid2DObject(self.logger, np.ones((2, 4)), np.arange(1, 4), np.arange(1, 3))

        with pytest.raises(ValueError):
            grids.Grid2DObject(self.logger, np.ones((4, 2, 3)), np.arange(1, 4), np.arange(1, 3))

        with pytest.raises(ValueError):
            grids.Grid3DObject(self.logger, 2 * np.ones((2, 3)), np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))

        with pytest.raises(ValueError):
            grids.Grid3DObject(self.logger, 2 * np.ones((7, 2, 3)), np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))

    def test_grid_area(self):
        lat = np.arange(89.5, -90, -1)
        lon = np.arange(0.5, 360)
        grid = grids.Grid2DObject(logger=self.logger, grid=np.ones((180, 360)), lat=lat, lon=lon)
        area = grid.get_grid_area()
        assert area.shape == grid.shape
        radius = get_constant('earths_radius_iers')

        area2 = (radius ** 2 * (1 * np.pi / 180) * 2 * np.cos(np.deg2rad(np.tile(lat[:, np.newaxis], (1, len(lon))))) *
                 np.sin(np.deg2rad(1 / 2)))
        assert np.allclose(area, area2)

        # Test if poles are included in the grid
        lat = np.arange(90, -90.5, -1)
        lon = np.arange(0, 360.5)
        grid = grids.Grid2DObject(logger=self.logger, grid=np.ones((181, 361)), lat=lat, lon=lon)
        area = grid.get_grid_area()
        area2 = (radius ** 2 * (1 * np.pi / 180) * 2 * np.cos(np.deg2rad(np.tile(lat[:, np.newaxis], (1, len(lon))))) *
                 np.sin(np.deg2rad(1 / 2)))
        assert np.allclose(area, area2)

    def test_Grid3D_to_Grid2D(self):
        grid3D = grids.Grid3DObject(self.logger, 2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid2D = grid3D.to_Grid2DObject(self.logger, 1)
        assert grid2D.shape == (2, 3)

    def test_Grid2D_to_Grid3D(self):
        grid2D = grids.Grid2DObject(self.logger, np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        grid3D = grid2D.to_Grid3DObject(self.logger, dt.date(2010, 1, 1))
        assert grid3D.shape == (1, 2, 3)
        assert grid3D.dates == np.array([dt.date(2010, 1, 1)])

    def test_Grid3DIce(self):
        """ Tests Grid3DIce Objects.
        Asserts:
        * correct init
        * correct ntime, nx, and ny
        * correct shape and time comparison between to Grid3DIce Objects
        * correctly raised errors
        """

        projection = {
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90,
            "longitude_of_prime_meridian": 0,
            "straight_vertical_longitude_from_pole": -45,
            "standard_parallel": 70}

        x = np.array([650000, 700000, 750000, 800000])
        y = np.array([-1700000, -1650000, -1600000])
        lon = np.array([[-24.0754982550788, -22.6198649480404, -21.1940564815423, -19.7988763545249],
                        [-23.4985656759521, -22.0112831979194, -20.5560452195835, -19.1336432059055],
                        [-22.8905516562483, -21.3706222693432, -19.8851651138554, -18.434948822922]])
        lat = np.array([[73.3130079746507, 73.1461700023956, 72.968894685674, 72.7815256304366],
                        [73.7348131397651, 73.5634602213933, 73.3814857677292, 73.1892565013253],
                        [74.1553279230074, 73.9792443646695, 73.7923545254972, 73.5950501091096]])

        im = np.ones((3, 3, 4))
        grid_ice = grids.Grid3DIceObject(self.logger, im, np.ones(3), x, y, lon, lat, projection)
        assert grid_ice.ntime == 3
        assert grid_ice.nx == 4
        assert grid_ice.ny == 3
        assert grid_ice.shape == (3, 3, 4)
        assert grid_ice.projection['grid_mapping_name'] == "polar_stereographic"

        grid_ice2 = grids.Grid3DIceObject(self.logger, 2 * im, np.ones(3), x, y, lon, lat, projection)
        assert grid_ice.same_grid(grid_ice2)
        assert grid_ice.same_time(grid_ice2)
        im = 3 * np.ones((2, 2, 3))
        grid_ice3 = grids.Grid3DIceObject(logger=self.logger,
                                          grid=im,
                                          dates=np.ones(2),
                                          x=x[0:3],
                                          y=y[0:2],
                                          lon=lon[0:2, 0:3],
                                          lat=lat[0:2, 0:3],
                                          projection=projection)
        assert grid_ice.same_time(grid_ice3) is False
        assert grid_ice.same_grid(grid_ice3) is False

        # Raise error wrong x y dimensions
        with pytest.raises(ValueError):
            grids.Grid3DIceObject(self.logger, np.ones((3, 3, 4)),
                                  np.ones(3), x[0:3], y[0:2],
                                  lon, lat, projection)
        # Raise error wrong date shape
        with pytest.raises(ValueError):
            grids.Grid3DIceObject(self.logger,
                                  np.ones((3, 3, 4)),
                                  np.ones(2), x, y,
                                  lon, lat, projection)
        # Raise error lon lat grid not fitting
        with pytest.raises(ValueError):
            grids.Grid3DIceObject(self.logger,
                                  np.ones((3, 3, 4)),
                                  np.ones(3), x, y,
                                  lon[0:2, 0:3], lat[0:2, 0:3], projection)

    def test_copy(self):
        grid3D = grids.Grid3DObject(self.logger,
                                    np.random.randint(0, 10, (5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))

        grid3D_copy = grid3D.copy(deep=False)
        assert np.allclose(grid3D.grid, grid3D_copy.grid)
        grid3D_copy.grid[1, 1] = 100
        assert np.allclose(grid3D.grid, grid3D_copy.grid)

        grid3D_copy = grid3D.copy(deep=True)
        assert np.allclose(grid3D.grid, grid3D_copy.grid)
        grid3D_copy.grid[1, 1] = 100
        assert ~np.allclose(grid3D.grid, grid3D_copy.grid)
