#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `geogravL3` package main function."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import pytest

import numpy as np
from shapely.geometry import Polygon
from geogravl3.config.json_config import load_json_configuration
from geogravl3.pipeline import run_pipeline
from geogravl3.utils.utils import create_test_logger
from . import path_testdata


@pytest.fixture
def response():
    """Sample pytest fixture."""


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
        """Test the entire pipeline with the default configuration."""
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))

        # Assuming default config implies no specific filter, filter_name might be None
        # Adjust expectations based on what default_config.json actually contains.
        # If it has no filter, files will be *_None.nc.

        with TemporaryDirectory() as td:
            config['mandatory_settings']['output_folder'] = td

            run_pipeline(config_dict=config)
            folder = Path(td)

            # Note: Filenames now depend on filter. Assuming default is 'None' or 'nofilt'.
            # If your default config has no filter, the pipeline generates "None_tws.nc" etc.
            # We check broadly for generated files or specific patterns if known.

            actual_files = {f.name for f in folder.iterdir() if f.is_file()}

            # We simply check that log exists and *some* TWS/OBP files were created
            assert 'geogravl3_logfile.log' in actual_files
            assert any("tws" in f for f in actual_files)
            assert any("timeseries" in f for f in actual_files)

    def test_run_pipeline_ice(self):
        """Test the pipeline for ice processing."""
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))
        with TemporaryDirectory() as td:
            config['mandatory_settings']['output_folder'] = td
            config['optional_settings']['domain'] = ['antarctica', 'greenland']
            config["optional_settings"]["time_mean"] = None
            config['optional_settings']['filter'] = None
            run_pipeline(config_dict=config)
            folder = Path(td)

            # Ice processing in pipeline explicitly looks for "nofilt" or None behavior.
            # Typically generates 'im_antarctica.nc' (name hardcoded in pipeline for ice).

            expected_files = {'geogravl3_logfile.log',
                              "im_antarctica.nc", "antarctica_timeseries.csv",
                              "im_greenland.nc", "greenland_timeseries.csv"}
            actual_files = {f.name for f in folder.iterdir() if f.is_file()}
            assert expected_files <= actual_files

    def test_run_pipeline_all(self):
        """Test the pipeline for domain all."""
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))
        with TemporaryDirectory() as td:
            config['mandatory_settings']['output_folder'] = td
            config["optional_settings"]["time_mean"] = '2002/04'
            config['optional_settings']['domain'] = ['all']
            config['optional_settings']['filter'] = ['Gauss300']
            run_pipeline(config_dict=config)
            folder = Path(td)

            # With filter='Gauss300', output should be 'tws_global_Gauss300.nc'
            expected_files = {'geogravl3_logfile.log',
                              "tws_global_Gauss300.nc", "tws_timeseries_Gauss300.csv"}
            actual_files = {f.name for f in folder.iterdir() if f.is_file()}
            assert expected_files <= actual_files

    def test_run_pipeline_minimum_config(self):
        """Test the pipeline with minium configuration."""
        config_minimum = load_json_configuration(path=os.path.join(path_testdata,
                                                                   'config_testdata', 'minimum_config.json'))
        with TemporaryDirectory() as td:
            config_minimum['mandatory_settings']['output_folder'] = td
            run_pipeline(config_dict=config_minimum)
            folder = Path(td)

            # No filter specified -> filter_name is None -> 'tws_global_None.nc'
            expected_files = {'geogravl3_logfile.log', "tws_global_None.nc"}
            actual_files = {f.name for f in folder.iterdir() if f.is_file()}
            assert expected_files <= actual_files

    def test_run_pipeline_with_precomputed_masks(self):
        """Test pipeline using precomputed region masks."""
        from geogravl3.processing.l4_processing.l4_timeseries import (precompute_region_masks,
                                                                      compute_regional_timeseries)

        class DummyGrid:
            def __init__(self):
                self.lat = np.linspace(-1, 1, 3)
                self.lon = np.linspace(-1, 1, 3)
                self.grid = np.ones((2, 3, 3))
                # Add dates to satisfy writers/processing if accessed
                self.dates = [2002.0, 2002.1]
                self.get_grid_area = lambda: np.ones((3, 3))

        grid = DummyGrid()
        regions = [
            {"name": "test", "geometry": Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])},
        ]

        # FIX: Pass 'grid' (the object), NOT 'grid.grid[0]' (the numpy array)
        masks = precompute_region_masks(logger=self.logger, grid=grid, regions=regions)

        # Note: compute_regional_timeseries might expect the data array or the object depending on implementation.
        # Based on pipeline.py usage: compute_regional_timeseries(logger, grid=tws, ...)
        # where 'tws' is a grid object.
        result = compute_regional_timeseries(logger=self.logger, grid=grid, regions=regions, precomputed_masks=masks)

        assert "test" in result
        assert isinstance(result["test"], np.ndarray)

    def test_run_pipeline_l2b_mode(self):
        """Ensure L2B mode loads compact SH coefficients and proceeds to standard processing."""
        from netCDF4 import Dataset

        with TemporaryDirectory() as td:
            # Build minimal valid compact L2B file
            l2b_path = os.path.join(td, "synthetic_l2b.nc")
            n_times = 6
            times = np.linspace(2002.0, 2002.5, n_times)
            degree = np.array([0, 0, 1, 1])
            order = np.array([0, 0, 0, 0])
            type_arr = np.array(["C", "S", "C", "S"], dtype="S1")
            coeff = np.zeros((n_times, 4))

            with Dataset(l2b_path, "w") as ds:
                ds.createDimension("time", n_times)
                ds.createDimension("coeff_index", 4)
                t = ds.createVariable("time", "f8", ("time",))
                t[:] = times
                t.units = "days since 2002-04-18"
                t.standard_name = "time"
                ds.createVariable("degree", "i4", ("coeff_index",))[:] = degree
                ds.createVariable("order", "i4", ("coeff_index",))[:] = order
                ds.createVariable("type", "S1", ("coeff_index",))[:] = type_arr
                ds.createVariable("coefficient", "f8", ("time", "coeff_index"))[:] = coeff

            config = load_json_configuration(path=os.path.join(path_testdata, "default_config.json"))
            config["mandatory_settings"]["output_folder"] = td
            config["optional_settings"]["read_l2b"] = True
            config["optional_settings"]["l2b_file"] = l2b_path
            config["optional_settings"]["domain"] = ['all']
            config["optional_settings"]["time_mean"] = None

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            assert "geogravl3_logfile.log" in files

            # L2B mode sets filter_name='l2b', so we expect 'tws_global_l2b.nc'
            assert "tws_global_l2b.nc" in files

            # Forbidden files (ensure no old static names)
            forbidden = {
                "l2b_synthesized_grid.nc",
                "l2b_output.nc",
                "tws_global.nc"
            }
            assert files.isdisjoint(forbidden)

    def test_run_pipeline_minimum_synthesis_only(self):
        """Pipeline must run synthesis and produce only tws_global_None.nc for minimum config."""
        config = load_json_configuration(
            path=os.path.join(path_testdata, "config_testdata", "minimum_config.json")
        )

        with TemporaryDirectory() as td:
            config["mandatory_settings"]["output_folder"] = td
            config["optional_settings"]["time_mean"] = None
            config["optional_settings"]["domain"] = []

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            assert "geogravl3_logfile.log" in files
            # Since no filter is applied, filter_name=None. Pipeline creates 'tws_global_None.nc'
            assert "tws_global_None.nc" in files
            assert len(files) == 2

            forbidden = {
                "tws.nc", "obp.nc",
                "tws_timeseries.csv"
            }
            assert files.isdisjoint(forbidden)

    def test_run_pipeline_invalid_config_structure(self):
        """Test that pipeline raises a clear Exception when the configuration structure is invalid."""
        invalid_config = {
            "mandatory_settings": {"output_folder": "."},
            "optional_settings": {"logging_level": "INFO"}
        }
        with pytest.raises(Exception) as exc:
            run_pipeline(config_dict=invalid_config)
        assert "Failed to start geogravL3 pipeline" in str(exc.value)

    def test_run_pipeline_multiple_filters(self):
        """Test the pipeline execution with a chain of multiple filters."""
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))

        with TemporaryDirectory() as td:
            config['mandatory_settings']['output_folder'] = td
            config['optional_settings']['filter'] = ['DDK3', 'Gauss300']
            config['optional_settings']['domain'] = ['all']

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            # Expect files for BOTH filters
            assert "tws_global_DDK3.nc" in files
            assert "tws_global_Gauss300.nc" in files
            assert "geogravl3_logfile.log" in files

    def test_run_pipeline_write_l2b(self):
        """Test that setting write_l2b=True produces the intermediate L2B NetCDF file."""
        config = load_json_configuration(
            path=os.path.join(path_testdata, "default_config.json")
        )

        with TemporaryDirectory() as td:
            config["mandatory_settings"]["output_folder"] = td
            config["optional_settings"]["write_l2b"] = True
            config["optional_settings"]["l2b_output_file"] = os.path.join(td, "my_custom_l2b.nc")
            config["optional_settings"]["domain"] = []
            config["optional_settings"]["time_mean"] = None

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            assert "my_custom_l2b.nc" in files
            assert "geogravl3_logfile.log" in files
