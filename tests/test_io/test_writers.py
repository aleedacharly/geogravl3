#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `geogravl3.io.writers` package."""

import datetime as dt
import os
from pathlib import Path
import csv
import pytest

import numpy as np
from netCDF4 import Dataset

from geogravl3.io.writers import write_nc, write_tws_nc, write_obp_nc, write_ice_nc
from geogravl3.datamodels.grids import Grid3DObject, Grid3DIceObject
from geogravl3.io.writers import save_timeseries_to_csv
from geogravl3.utils.utils import create_test_logger
from geogravl3.io.writers import write_spherical_harmonic_coefficients_to_netcdf
from geogravl3.datamodels.shc import SHObject


class TestWriters:
    """Tests for `io.writers` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestWriters class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestWriters class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_write_nc_ok(self):
        """
        Test case to validate the functionality of the `write_nc` function.

        This test will:
        - Define test parameters, including filename, dimensions and their names, units, variables, their names,
            units, and dimensions.
        - Call the `write_nc` function with the defined parameters.
        - Ensure that the NetCDF file is created successfully.
        - Open the generated NetCDF file and verify its contents:
            - Check that all variable and dimension names are present in the file.
            - Assert that the data for each variable matches the expected data.
            - Assert that the data for each dimension matches the expected data.
        - Remove the created file after validation.
        """
        # Enter test parameters
        filename = "test.nc"
        dimensions = [np.arange(10), np.arange(20)]
        dimension_names = ["dim1", "dim2"]
        dimension_units = ["meters", "seconds"]
        variables = [np.ones((10, 20)), np.zeros((10, 20))]
        variable_names = ["var1", "var2"]
        variable_units = ["unit1", "unit2"]
        variable_dimensions = [["dim1", "dim2"], ["dim1", "dim2"]]

        # Execute the method with test parameters
        write_nc(
            filename=filename, dimensions=dimensions, dimension_names=dimension_names,
            dimension_units=dimension_units, variables=variables,
            variable_names=variable_names, variable_units=variable_units,
            variable_dimensions=variable_dimensions
        )

        # Check that the file got created
        assert os.path.isfile(filename)

        # Read the file back in and validate contents
        with Dataset(filename) as ds:
            assert set(ds.variables.keys()) == set(variable_names + dimension_names)
            for name in variable_names:
                assert ds.variables[name][:].tolist() == variables[variable_names.index(name)].tolist()
            for name in dimension_names:
                assert ds.variables[name][:].tolist() == dimensions[dimension_names.index(name)].tolist()
        os.remove(filename)

    def test_write_nc_exception(self):
        """
        Tests the write_nc function from the writers module to ensure it raises a ValueError when given incorrect or
        incompatible inputs.

        Parameters:
          None

        Sets up variables including:
        - filename: Name of the output NetCDF file to be created.
        - dimensions: List containing arrays representing the dimensions of the data.
        - dimension_names: List of names for each dimension, intentionally left empty to trigger the exception.
        - dimension_units: List of units corresponding to each dimension.
        - variables: List of arrays representing variables to be stored in the NetCDF file.
        - variable_names: List of names for each variable.
        - variable_units: List of units for each variable.
        - variable_dimensions: List mapping each variable to its corresponding dimension names.

        The test asserts that calling the write_nc function with these parameters raises a ValueError,
        indicating the input is not valid for file creation, typically due to mismatching dimension and variable
        specifications. It attempts to delete the created file afterward, even if an error is raised.
        """
        filename = "test.nc"
        dimensions = [np.arange(10)]
        dimension_names = []
        dimension_units = ["meters"]
        variables = [np.ones(10)]
        variable_names = ["var1"]
        variable_units = ["unit1"]
        variable_dimensions = [["dim1"]]

        # Execute the function
        with pytest.raises(ValueError):
            write_nc(
                filename=filename, dimensions=dimensions, dimension_names=dimension_names,
                dimension_units=dimension_units, variables=variables,
                variable_names=variable_names, variable_units=variable_units,
                variable_dimensions=variable_dimensions
            )
        os.remove(filename)

    def make_dummy_grid3d(self, shape=(2, 3, 4)):
        """Helper to create a dummy Grid3DObject with random data."""
        ntime, nlat, nlon = shape
        grid = np.random.rand(ntime, nlat, nlon)
        dates = np.array([dt.date(2002, 4, 18) + dt.timedelta(days=i) for i in range(ntime)])
        lat = np.linspace(-90, 90, nlat)
        lon = np.linspace(-180, 180, nlon)
        return Grid3DObject(logger=self.logger, grid=grid, dates=dates, lon=lon, lat=lat)

    def test_write_tws_nc_valid(self, tmp_path: Path):
        """Test writing a valid TWS NetCDF file with matching Grid3DObjects."""
        filename = tmp_path / "tws_valid.nc"
        tws = self.make_dummy_grid3d()
        std_tws = self.make_dummy_grid3d(shape=tws.grid.shape)

        # Ensure coords/dates match
        std_tws.grid = np.random.rand(*tws.grid.shape)
        std_tws.dates = tws.dates
        std_tws.lat = tws.lat
        std_tws.lon = tws.lon

        # Call function
        write_tws_nc(self.logger, str(filename), tws, std_tws)

        # Reopen file and check variables
        with Dataset(filename, "r") as nc:
            assert "tws" in nc.variables
            assert "std_tws" in nc.variables
            assert nc.variables["tws"].shape == tws.grid.shape
            assert nc.variables["lat"][:].shape[0] == tws.nlat
            assert nc.variables["lon"][:].shape[0] == tws.nlon
            assert nc.variables["time"][:].shape[0] == tws.ntime

    def test_write_tws_nc_shape_mismatch(self, tmp_path: Path):
        """Test that mismatched shapes raise a ValueError."""
        filename = tmp_path / "tws_invalid.nc"
        tws = self.make_dummy_grid3d(shape=(2, 3, 4))
        std_tws = self.make_dummy_grid3d(shape=(3, 3, 4))  # mismatched time dimension

        with pytest.raises(ValueError, match="same shape"):
            write_tws_nc(self.logger, str(filename), tws, std_tws)

    def test_write_obp_nc_valid(self, tmp_path: Path):
        """Test writing a valid OBP NetCDF file with matching Grid3DObjects."""
        filename = tmp_path / "obp_valid.nc"
        barslv = self.make_dummy_grid3d()
        std_barslv = self.make_dummy_grid3d(shape=barslv.grid.shape)
        resobp = self.make_dummy_grid3d(shape=barslv.grid.shape)
        std_resobp = self.make_dummy_grid3d(shape=barslv.grid.shape)

        # Ensure coords/dates match
        for obj in [std_barslv, resobp, std_resobp]:
            obj.grid = np.random.rand(*barslv.grid.shape)
            obj.dates = barslv.dates
            obj.lat = barslv.lat
            obj.lon = barslv.lon

        write_obp_nc(self.logger, str(filename), barslv, std_barslv, resobp, std_resobp)

        with Dataset(filename, "r") as nc:
            assert "barslv" in nc.variables
            assert "std_barslv" in nc.variables
            assert "resobp" in nc.variables
            assert "std_resobp" in nc.variables
            assert nc.variables["barslv"].shape == barslv.grid.shape

    def test_write_obp_nc_shape_mismatch(self, tmp_path: Path):
        """Test that mismatched shapes raise a ValueError."""
        filename = tmp_path / "obp_invalid.nc"
        barslv = self.make_dummy_grid3d(shape=(2, 3, 4))
        std_barslv = self.make_dummy_grid3d(shape=(3, 3, 4))  # wrong shape
        resobp = self.make_dummy_grid3d(shape=(2, 3, 4))
        std_resobp = self.make_dummy_grid3d(shape=(2, 3, 4))

        with pytest.raises(ValueError, match="same shape"):
            write_obp_nc(self.logger, str(filename), barslv, std_barslv, resobp, std_resobp)

    def make_dummy_grid3dice(self, shape=(2, 3, 4)):
        """Helper to create a dummy Grid3DIceObject with random data."""
        ntime, ny, nx = shape
        grid = np.random.rand(ntime, ny, nx)
        dates = np.array([dt.date(2002, 4, 18) + dt.timedelta(days=i) for i in range(ntime)])
        x = np.linspace(0, 1000, nx)
        y = np.linspace(0, 1000, ny)
        lon = np.linspace(-180, 180, nx).reshape(1, -1).repeat(ny, axis=0)
        lat = np.linspace(-90, 90, ny).reshape(-1, 1).repeat(nx, axis=1)
        projection = {
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90.0,
        }
        return Grid3DIceObject(self.logger, grid, dates, x, y, lon, lat, projection)

    def test_write_ice_nc_valid(self, tmp_path: Path):
        """Test writing a valid ICE NetCDF file."""
        filename = tmp_path / "ice_valid.nc"
        dm = self.make_dummy_grid3dice()
        area = self.make_dummy_grid3dice()

        write_ice_nc(str(filename), dm, area)

        with Dataset(filename, "r") as nc:
            # Variables exist
            assert "dm" in nc.variables
            assert "area" in nc.variables
            assert "crs" in nc.variables

            # Shapes match
            assert nc.variables["dm"].shape == dm.grid.shape
            assert nc.variables["area"].shape == area.shape

            # CRS attributes written correctly
            crs = nc.variables["crs"]
            for key, value in dm.projection.items():
                assert getattr(crs, key) == value

    def test_write_ice_nc_area_shape_mismatch(self, tmp_path: Path):
        """Test that mismatched area shape raises ValueError."""
        filename = tmp_path / "ice_invalid.nc"
        dm = self.make_dummy_grid3dice(shape=(2, 3, 4))
        area = self.make_dummy_grid3dice(shape=(2, 5, 4))  # wrong shape

        with pytest.raises(ValueError):
            write_ice_nc(str(filename), dm, area)

    def test_save_timeseries_to_csv(self, tmp_path):
        means = {"r1": np.array([1.0, 2.0]), "r2": np.array([3.0, 4.0])}
        stds = {"r1": np.array([0.1, 0.2]), "r2": np.array([0.3, 0.4])}
        dates = [dt.datetime(2000, 1, 1, 12, 0),
                 dt.datetime(2000, 2, 1, 12, 0)]

        out_path = tmp_path / "timeseries.csv"
        save_timeseries_to_csv(means, stds, dates, out_path)

        with open(out_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)

        # header check
        expected_header = ["date[YYYY-MM-DD]", "r1_mean", "r2_mean", "r1_std", "r2_std"]
        assert rows[0] == expected_header
        # first data line check
        assert rows[1][0] == "2000-01-01"
        assert abs(float(rows[1][1]) - 1.0) < 1e-12
        assert abs(float(rows[1][4]) - 0.3) < 1e-12

    def test_write_l2b_compact_nc(self, tmp_path):
        """Test writing compact L2B SH coefficients to NetCDF."""

        # Dummy SHObject
        cnm = np.array([[1.0, 0.0], [2.0, 3.0]])
        snm = np.array([[0.0, 0.0], [4.0, 5.0]])
        sh_list = [
            SHObject(logger=self.logger, date=dt.date(2020, 1, 1), cnm=cnm, snm=snm)
        ]

        outfile = tmp_path / "l2b.nc"
        write_spherical_harmonic_coefficients_to_netcdf(
            logger=self.logger,
            filename=str(outfile),
            spherical_harmonic_objects=sh_list
        )

        # Validate file
        with Dataset(outfile, "r") as nc:
            assert "degree" in nc.variables
            assert "order" in nc.variables
            assert "type" in nc.variables
            assert "coefficient" in nc.variables     # FIXED indentation

            typ = nc["type"][:]
            assert b"C" in typ
            assert b"S" in typ

    def test_save_ice_timeseries_to_csv(self, tmp_path):
        """Test saving basin-specific ice time series to CSV."""
        from geogravl3.io.writers import save_ice_timeseries_to_csv
        import datetime as dt
        import csv
        import numpy as np

        # Use data setup from 'main' (datetime objects and distinct values)
        means = {1: np.array([1.1, 2.2]), 2: np.array([3.3, 4.4])}
        stds = {1: np.array([0.1, 0.2]), 2: np.array([0.3, 0.4])}
        dates = [dt.datetime(2000, 1, 1, 12, 0),
                 dt.datetime(2000, 2, 1, 12, 0)]

        out_path = tmp_path / "ice_timeseries.csv"
        # Ensure arguments match the function signature
        save_ice_timeseries_to_csv(means, stds, dates, str(out_path))

        with open(out_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)

        # Use 'main' expectations: Headers should now include units
        expected_header = ["date[YYYY-MM-DD]", "basin_1_mean[kg/m^2]", "basin_2_mean[kg/m^2]",
                           "basin_1_std[kg/m^2]", "basin_2_std[kg/m^2]"]
        assert rows[0] == expected_header

        # Check first data row matches the 'main' input data
        assert rows[1][0] == "2000-01-01"
        assert abs(float(rows[1][1]) - 1.1) < 1e-12  # basin 1 mean
        assert abs(float(rows[1][3]) - 0.1) < 1e-12   # basin 1 std
