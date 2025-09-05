import os

import numpy as np

import os_l3_publication.grid_objects as grids
import pytest

class TestGridObject:
    """Tests for `GridObjects class` part of the package."""

    root_path = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestGridObject class")
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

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
        grid2D = grids.Grid2DObject(np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        grid2D_same = grids.Grid2DObject(2 * np.ones((2, 3)),
                                         np.arange(1, 4), np.arange(1, 3))
        grid2D_notsameshape = grids.Grid2DObject(2 * np.ones((3, 4)),
                                                 np.arange(1, 5), np.arange(1, 4))
        grid2D_notsamecoordinates = grids.Grid2DObject(2 * np.ones((3, 4)),
                                                        np.arange(2, 6), np.arange(1, 4))

        grid3D_same = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                         np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_notsameshape = grids.Grid3DObject(2 * np.ones((5, 3, 4)),
                                            np.arange(1, 6), np.arange(1, 5), np.arange(1, 4))
        grid3D_notsamecoordinates = grids.Grid3DObject(2 * np.ones((5, 3, 4)),
                                                 np.arange(1, 6), np.arange(2, 6), np.arange(1, 4))

        assert grid2D.same_coords(grid2D_same) == True
        assert grid2D.same_coords(grid2D_notsameshape) == False
        assert grid2D.same_coords(grid2D_notsamecoordinates) == False

        assert grid2D.same_coords(grid3D_same) == True
        assert grid2D.same_coords(grid3D_notsameshape) == False
        assert grid2D.same_coords(grid3D_notsamecoordinates) == False

    def test_nlat(self):
        """
        Test the function nlat of a grid object.

        The function tests:
        - Correct length of 2D grid lat
        - Correct length of 3D grid lat
        """
        grid2D = grids.Grid2DObject(np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        assert grid2D.nlat == 2
        grid3D = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.nlat == 2

    def test_nlon(self):
        """
        Test the function nlon of a grid object.

        The function tests:
        - Correct length of 2D grid lon
        - Correct length of 3D grid lon
        """
        grid2D = grids.Grid2DObject(np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        assert grid2D.nlon == 3
        grid3D = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.nlon == 3

    def test_shape(self):
        """
        Test the function shape of a grid object.

        The function tests:
        - Correct shape of 2D grid
        - Correct shape of 3D grid
        """
        grid2D = grids.Grid2DObject(np.ones((2, 3)), np.arange(1, 4), np.arange(1, 3))
        assert grid2D.shape == (2, 3)
        grid3D = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.shape == (5, 2, 3)

    def test_same_time(self):
        """
        Test the function same_time of two grid3D objects.

        The function tests:
        - Correct time of 3D grid against 3D grid.
        - Incorrect time of 3D grid against 3D grid.

        """
        grid3D = grids.Grid3DObject(np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_same = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                         np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_notsame = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                            np.arange(2, 7), np.arange(1, 4), np.arange(1, 3))

        assert grid3D.same_time(grid3D_same) == True
        assert grid3D.same_time(grid3D_notsame) == False

    def test_same_grid(self):
        """
       Test the function same_grid of two grid3D objects.

       The function tests:
       - Correct shape of 3D grid against 3D grid.
       - Incorrect shape of 3D grid against 3D grid.

       """
        grid3D = grids.Grid3DObject(np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_same = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                         np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        grid3D_notsameshape = grids.Grid3DObject(2 * np.ones((6, 3, 4)),
                                            np.arange(1, 7), np.arange(1, 5), np.arange(1, 4))
        grid3D_notsamecoordiantes = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                         np.arange(2, 7), np.arange(2, 5), np.arange(2, 4))

        assert grid3D.same_coords(grid3D_same) == True
        assert grid3D.same_coords(grid3D_notsameshape) == False
        assert grid3D.same_coords(grid3D_notsamecoordiantes) == False

    def test_ntime(self):
        """
        Test the function ntime of a grid3D object.

        The function tests:
        - Correct length of 3D grid time
        """
        grid3D = grids.Grid3DObject(2 * np.ones((5, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
        assert grid3D.ntime == 5

    def test_init(self):
        """
        Test the init functions.

        The function tests:
        - Inconsistent shapes of grid, lon, and lat raises a 'ValueError'

        """
        with pytest.raises(ValueError):
            grid2D = grids.Grid2DObject(np.ones((2, 4)), np.arange(1, 4), np.arange(1, 3))

        with pytest.raises(ValueError):
            grid2D = grids.Grid2DObject(np.ones((4, 2, 3)), np.arange(1, 4), np.arange(1, 3))

        with pytest.raises(ValueError):
            grid3D = grids.Grid3DObject(2 * np.ones((2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))

        with pytest.raises(ValueError):
            grid3D = grids.Grid3DObject(2 * np.ones((7, 2, 3)),
                                    np.arange(1, 6), np.arange(1, 4), np.arange(1, 3))
