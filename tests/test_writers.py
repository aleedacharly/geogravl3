#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam

import datetime as dt
import numpy as np
import pytest
from netCDF4 import Dataset
from pathlib import Path

from os_l3_publication.writers import write_tws_nc, write_obp_nc, write_ice_nc
from os_l3_publication.grid_objects import Grid3DObject, Grid3DIceObject


def make_dummy_grid3d(shape=(2, 3, 4)):
    """Helper to create a dummy Grid3DObject with random data."""
    ntime, nlat, nlon = shape
    grid = np.random.rand(ntime, nlat, nlon)
    dates = np.array([dt.date(2002, 4, 18) + dt.timedelta(days=i) for i in range(ntime)])
    lat = np.linspace(-90, 90, nlat)
    lon = np.linspace(-180, 180, nlon)
    return Grid3DObject(grid, dates, lon, lat)


def test_write_tws_nc_valid(tmp_path: Path):
    """Test writing a valid TWS NetCDF file with matching Grid3DObjects."""
    filename = tmp_path / "tws_valid.nc"
    tws = make_dummy_grid3d()
    std_tws = make_dummy_grid3d(shape=tws.grid.shape)

    # Ensure coords/dates match
    std_tws.grid = np.random.rand(*tws.grid.shape)
    std_tws.dates = tws.dates
    std_tws.lat = tws.lat
    std_tws.lon = tws.lon

    # Call function
    write_tws_nc(str(filename), tws, std_tws)

    # Reopen file and check variables
    with Dataset(filename, "r") as nc:
        assert "tws" in nc.variables
        assert "std_tws" in nc.variables
        assert nc.variables["tws"].shape == tws.grid.shape
        assert nc.variables["lat"][:].shape[0] == tws.nlat
        assert nc.variables["lon"][:].shape[0] == tws.nlon
        assert nc.variables["time"][:].shape[0] == tws.ntime


def test_write_tws_nc_shape_mismatch(tmp_path: Path):
    """Test that mismatched shapes raise a ValueError."""
    filename = tmp_path / "tws_invalid.nc"
    tws = make_dummy_grid3d(shape=(2, 3, 4))
    std_tws = make_dummy_grid3d(shape=(3, 3, 4))  # mismatched time dimension

    with pytest.raises(ValueError, match="same shape"):
        write_tws_nc(str(filename), tws, std_tws)


def test_write_obp_nc_valid(tmp_path: Path):
    """Test writing a valid OBP NetCDF file with matching Grid3DObjects."""
    filename = tmp_path / "obp_valid.nc"
    barslv = make_dummy_grid3d()
    std_barslv = make_dummy_grid3d(shape=barslv.grid.shape)
    resobp = make_dummy_grid3d(shape=barslv.grid.shape)
    std_resobp = make_dummy_grid3d(shape=barslv.grid.shape)

    # Ensure coords/dates match
    for obj in [std_barslv, resobp, std_resobp]:
        obj.grid = np.random.rand(*barslv.grid.shape)
        obj.dates = barslv.dates
        obj.lat = barslv.lat
        obj.lon = barslv.lon

    write_obp_nc(str(filename), barslv, std_barslv, resobp, std_resobp)

    with Dataset(filename, "r") as nc:
        assert "barslv" in nc.variables
        assert "std_barslv" in nc.variables
        assert "resobp" in nc.variables
        assert "std_resobp" in nc.variables
        assert nc.variables["barslv"].shape == barslv.grid.shape


def test_write_obp_nc_shape_mismatch(tmp_path: Path):
    """Test that mismatched shapes raise a ValueError."""
    filename = tmp_path / "obp_invalid.nc"
    barslv = make_dummy_grid3d(shape=(2, 3, 4))
    std_barslv = make_dummy_grid3d(shape=(3, 3, 4))  # wrong shape
    resobp = make_dummy_grid3d(shape=(2, 3, 4))
    std_resobp = make_dummy_grid3d(shape=(2, 3, 4))

    with pytest.raises(ValueError, match="same shape"):
        write_obp_nc(str(filename), barslv, std_barslv, resobp, std_resobp)


def make_dummy_grid3dice(shape=(2, 3, 4)):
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
    return Grid3DIceObject(grid, dates, x, y, lon, lat, projection)


def test_write_ice_nc_valid(tmp_path: Path):
    """Test writing a valid ICE NetCDF file."""
    filename = tmp_path / "ice_valid.nc"
    dm = make_dummy_grid3dice()
    area = np.random.rand(dm.ny, dm.nx)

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


def test_write_ice_nc_area_shape_mismatch(tmp_path: Path):
    """Test that mismatched area shape raises ValueError."""
    filename = tmp_path / "ice_invalid.nc"
    dm = make_dummy_grid3dice(shape=(2, 3, 4))
    area = np.random.rand(5, 5)  # wrong shape

    with pytest.raises(ValueError, match="area must match"):
        write_ice_nc(str(filename), dm, area)
