# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Unit test package for geogravl3 L4 processing."""

import csv
from datetime import date

import numpy as np
from shapely.geometry import Polygon

from geogravl3.datamodels.grids import Grid2DObject
from geogravl3.io.writers import save_timeseries_to_csv
from geogravl3.processing.l4_processing.l4_timeseries import (
    compute_regional_timeseries,
    compute_regional_timeseries_std,
    compute_regional_ice_timeseries,
    compute_regional_ice_timeseries_std, precompute_region_masks
)
from geogravl3.utils.utils import create_test_logger


class DummyGrid3D:
    def __init__(self):
        self.lat = np.array([0, 1])
        self.lon = np.array([0, 1])
        self.dates = np.array([date(2000, 1, 1), date(2000, 2, 1)])
        self.grid = np.array([
            [[1, 2],
             [3, 4]],
            [[2, 3],
             [4, 5]],
        ])

    def get_grid_area(self):
        # Simplified uniform area for test
        return np.ones((len(self.lat), len(self.lon)))


def test_compute_latitudinal_mean_timeseries_square_region():
    grid = DummyGrid3D()
    regions = [
        {
            "name": "square",
            "geometry": Polygon([
                (-0.5, -0.5),
                (1.5, -0.5),
                (1.5, 1.5),
                (-0.5, 1.5)
            ]),
        }
    ]
    logger = create_test_logger()
    result = compute_regional_timeseries(logger=logger, grid=grid, regions=regions)
    assert "square" in result
    ts = result["square"]
    assert np.allclose(ts, [2.5, 3.5], atol=1e-4)


def test_compute_latitudinal_mean_timeseries_empty_region():
    grid = DummyGrid3D()
    regions = [
        {
            "name": "outside",
            "geometry": Polygon([
                (10, 10), (11, 10), (11, 11), (10, 11)
            ]),
        }
    ]
    logger = create_test_logger()
    result = compute_regional_timeseries(logger=logger, grid=grid, regions=regions)
    assert np.isnan(result["outside"]).all()


def test_different_grid_formats():
    logger = create_test_logger()
    grid = Grid2DObject(logger=logger,
                        lon=np.arange(0.5, 360),
                        lat=np.arange(-89.5, 90),
                        grid=np.ones((180, 360)))

    regions = [
        {
            "name": "test",
            "geometry": Polygon([
                (-1, -1),
                (2, -1),
                (2, 1),
                (-1, 1)
            ]),
        }
    ]
    region_masks = precompute_region_masks(logger=logger, grid=grid, regions=regions)

    expected_mask = np.full((180, 360), False)
    expected_mask[89, 0:2] = True
    expected_mask[90, 0:2] = True
    expected_mask[89, -1] = True
    expected_mask[90, -1] = True

    assert np.allclose(region_masks['test'], expected_mask)


class DummyGrid3D_Std:
    def __init__(self):
        self.lat = np.array([0, 1])
        self.lon = np.array([0, 1])
        self.dates = np.array([date(2000, 1, 1), date(2000, 2, 1)])
        self.grid = np.array([
            [[1, 2],
             [3, 4]],
            [[2, 3],
             [4, 5]],
        ])

    def get_grid_area(self):
        return np.ones((len(self.lat), len(self.lon)))


def test_compute_tws_obp_std_basic():
    grid = DummyGrid3D_Std()
    regions = [
        {
            "name": "square",
            "geometry": Polygon([
                (-0.5, -0.5),
                (1.5, -0.5),
                (1.5, 1.5),
                (-0.5, 1.5)
            ]),
        }
    ]
    logger = create_test_logger()
    result = compute_regional_timeseries_std(logger=logger, grid=grid, regions=regions)
    assert "square" in result
    ts = result["square"]
    assert ts.shape == (2,)
    assert np.all(ts > 0)


def test_compute_tws_obp_std_empty_region():
    grid = DummyGrid3D_Std()
    regions = [
        {
            "name": "outside",
            "geometry": Polygon([
                (10, 10), (11, 10), (11, 11), (10, 11)
            ]),
        }
    ]
    logger = create_test_logger()
    result = compute_regional_timeseries_std(logger=logger, grid=grid, regions=regions)
    assert np.isnan(result["outside"]).all()


def test_save_timeseries_to_csv(tmp_path):
    means = {"r1": np.array([1.0, 2.0]), "r2": np.array([3.0, 4.0])}
    stds = {"r1": np.array([0.1, 0.2]), "r2": np.array([0.3, 0.4])}
    dates = [date(2000, 1, 1), date(2000, 2, 1)]

    out_path = tmp_path / "timeseries.csv"
    save_timeseries_to_csv(means_dict=means, stds_dict=stds, dates=dates, file_path=out_path)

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


class DummyIceGrid:
    """Simple dummy Grid3DIceObject for area-weighted ice mean tests."""
    def __init__(self):
        self.grid = np.array([
            [[1, 2],
             [3, 4]],
            [[2, 3],
             [4, 5]],
        ])
        self.dates = np.array(["2000-01-01", "2000-02-01"])


def test_compute_area_weighted_mean_ice_timeseries_basic():
    """Test mean ice-mass timeseries for two basins."""
    grid = DummyIceGrid()
    area = np.ones((2, 2))
    basin_dict = {
        1: {"mask": np.array([[1, 1], [0, 0]], dtype=bool), "area": area},
        2: {"mask": np.array([[0, 0], [1, 1]], dtype=bool), "area": area},
    }

    result = compute_regional_ice_timeseries(grid=grid, basin_dict=basin_dict)
    assert 1 in result and 2 in result
    np.testing.assert_allclose(result[1], [1.5, 2.5])
    np.testing.assert_allclose(result[2], [3.5, 4.5])


def test_compute_time_dependent_std_ice(monkeypatch):
    """Test std calculation with mock harmonic reduction and Gaussian filter."""

    class DummyGrid:
        def __init__(self):
            self.grid = np.random.rand(15, 2, 2)
            self.lon = np.arange(0, 2)
            self.lat = np.arange(0, 2)
            self.dates = np.array([date(y, 1, 16) for y in np.arange(2002, 2017)])

    dummy_grid = DummyGrid()

    basin_dict = {
        1: {"mask": np.array([[1, 0], [0, 1]], dtype=bool), "area": np.ones((2, 2))},
    }

    # Mock apply_harmonic_components_grid and gaussian_filter_grid
    def mock_apply(grid, components=None, *args, **kwargs):
        return {"output": grid}  # return unchanged

    def mock_gaussian(grid3d, sigma, cutdist, *args, **kwargs):
        return grid3d  # return unchanged
    monkey_target = "geogravl3.processing.timeseries.apply_harmonic_components_grid"
    monkeypatch.setattr(monkey_target, mock_apply)
    monkey_target = "geogravl3.processing.l4_processing.l4_timeseries.gaussian_filter_grid"
    monkeypatch.setattr(monkey_target, mock_gaussian)
    logger = create_test_logger()
    result = compute_regional_ice_timeseries_std(logger=logger, grid=dummy_grid, basin_dict=basin_dict)
    assert 1 in result
    ts = result[1]
    assert ts.shape == (15,)
    assert np.all(ts >= 0)
