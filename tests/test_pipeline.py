#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `geogravL3` package."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import pytest
import numpy as np

from geogravl3.config.json_config import load_json_configuration
from geogravl3.pipeline import run_pipeline
from geogravl3.utils.utils import create_test_logger
from . import path_testdata


@pytest.fixture
def response():
    """
    Sample pytest fixture.

    See more at: https://doc.pytest.org/en/latest/explanation/fixtures.html
    """


class Test_Pipeline:
    """Tests for `pipeline` package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up Test_Pipeline class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down Test_Pipeline class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_run_pipeline(self):
        """Test the entire pipeline."""
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))
        with TemporaryDirectory() as td:
            config['default_settings']['output_folder'] = td
            # config['optional_settings']['domain'] = ['land', 'greenland', 'ocean', 'all']
            # expected_files = {'geogravl3_logfile.log',
            #                   "tws.nc", "tws_global.nc", "obp.nc", "im_greenland.nc",
            #                   "tws_timeseries.csv", 'barslv_timeseries.csv',
            #                   'resobp_timeseries.csv', "greenland_timeseries.csv"}

            config['optional_settings']['domain'] = ['land']
            run_pipeline(config_dict=config)
            folder = Path(td)
            expected_files = {'geogravl3_logfile.log',
                              "tws.nc", "tws_timeseries.csv"}
            actual_files = {f.name for f in folder.iterdir() if f.is_file()}
            assert expected_files <= actual_files

            config['optional_settings']['domain'] = ['greenland']
            config['optional_settings']['filter'] = None
            run_pipeline(config_dict=config)
            folder = Path(td)
            expected_files = {'geogravl3_logfile.log',
                              "im_greenland.nc", "greenland_timeseries.csv"}
            actual_files = {f.name for f in folder.iterdir() if f.is_file()}
            assert expected_files <= actual_files

            config['optional_settings']['domain'] = ['all']
            config['optional_settings']['filter'] = ['Gauss300']
            run_pipeline(config_dict=config)
            folder = Path(td)
            expected_files = {'geogravl3_logfile.log',
                              "tws_global.nc", "tws_timeseries.csv"}
            actual_files = {f.name for f in folder.iterdir() if f.is_file()}
            assert expected_files <= actual_files


class Test_ResultObjects:
    """Tests for class `_ResultObjects`."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up Test_ResultObjects class")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down Test_ResultObjects class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_run_pipeline_with_precomputed_masks(self, tmp_path):
        """Test pipeline using precomputed region masks."""
        from shapely.geometry import Polygon
        from geogravl3.processing.l4_processing.l4_timeseries import (precompute_region_masks,
                                                                      compute_regional_timeseries)

        class DummyGrid:
            def __init__(self):
                self.lat = np.linspace(-1, 1, 3)
                self.lon = np.linspace(-1, 1, 3)
                self.grid = np.ones((2, 3, 3))
                self.get_grid_area = lambda: np.ones((3, 3))

        grid = DummyGrid()
        regions = [
            {"name": "test", "geometry": Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])},
        ]

        masks = precompute_region_masks(grid=grid, regions=regions)
        result = compute_regional_timeseries(grid=grid, regions=regions, precomputed_masks=masks)
        assert "test" in result
        assert isinstance(result["test"], np.ndarray)
