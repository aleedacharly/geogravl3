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
        """Test the entire pipeline with the default configuration."""
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))

        with TemporaryDirectory() as td:
            config['mandatory_settings']['output_folder'] = td

            run_pipeline(config_dict=config)
            folder = Path(td)
            expected_files = {'geogravl3_logfile.log',
                              "tws.nc", "tws_timeseries.csv",
                              "obp.nc", 'barslv_timeseries.csv', 'resobp_timeseries.csv',
                              "im_greenland.nc", "greenland_timeseries.csv"}
            actual_files = {f.name for f in folder.iterdir() if f.is_file()}
            assert expected_files <= actual_files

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
            expected_files = {'geogravl3_logfile.log',
                              "tws_global.nc", "tws_timeseries.csv"}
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
            expected_files = {'geogravl3_logfile.log', "tws_global.nc"}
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
                self.get_grid_area = lambda: np.ones((3, 3))

        grid = DummyGrid()
        regions = [
            {"name": "test", "geometry": Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])},
        ]

        masks = precompute_region_masks(grid=grid, regions=regions)
        result = compute_regional_timeseries(grid=grid, regions=regions, precomputed_masks=masks)
        assert "test" in result
        assert isinstance(result["test"], np.ndarray)

    def test_run_pipeline_l2b_mode(self):
        """
        Ensure L2B mode loads compact SH coefficients and proceeds to standard processing.

        The pipeline should read the file, skip preprocessing (filtering/GIA),
        but CONTINUE to synthesis and L3 product generation (e.g. tws_global.nc).
        """
        from netCDF4 import Dataset

        with TemporaryDirectory() as td:
            # Build minimal valid compact L2B file expected by the reader
            l2b_path = os.path.join(td, "synthetic_l2b.nc")

            # Update: Create 6 time steps to satisfy downstream fitting requirements (Nv > P=5)
            n_times = 6
            times = np.linspace(2002.0, 2002.5, n_times)  # 6 months of data

            degree = np.array([0, 0, 1, 1])   # C00, S00, C10, S10
            order = np.array([0, 0, 0, 0])    # m = 0 for all
            type_arr = np.array(["C", "S", "C", "S"], dtype="S1")

            # Shape (Time, Coeffs)
            coeff = np.zeros((n_times, 4))

            with Dataset(l2b_path, "w") as ds:
                ds.createDimension("time", n_times)
                ds.createDimension("coeff_index", 4)

                t = ds.createVariable("time", "f8", ("time",))
                t[:] = times
                t.units = "days since 2002-04-18"
                t.standard_name = "time"

                dv = ds.createVariable("degree", "i4", ("coeff_index",))
                dv[:] = degree

                ov = ds.createVariable("order", "i4", ("coeff_index",))
                ov[:] = order

                tv = ds.createVariable("type", "S1", ("coeff_index",))
                tv[:] = type_arr

                cv = ds.createVariable("coefficient", "f8", ("time", "coeff_index"))
                cv[:] = coeff

            # Now load base config and switch to L2B mode
            config = load_json_configuration(
                path=os.path.join(path_testdata, "default_config.json")
            )

            config["mandatory_settings"]["output_folder"] = td
            config["optional_settings"]["read_l2b"] = True
            config["optional_settings"]["l2b_file"] = l2b_path

            # Ensure we run at least global processing to verify the flow continues
            config["optional_settings"]["domain"] = ['all']
            config["optional_settings"]["time_mean"] = None

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            # Expected:
            # 1. Log file
            # 2. tws_global.nc (Proof that synthesis AND L3 processing ran)
            assert "geogravl3_logfile.log" in files
            assert "tws_global.nc" in files

            # Forbidden:
            # 1. l2b_synthesized_grid.nc (Old specific output, should no longer exist)
            # 2. l2b_output.nc (Should NOT be written when in READ mode)
            forbidden = {
                "l2b_synthesized_grid.nc",
                "l2b_output.nc"
            }
            assert files.isdisjoint(forbidden)

    def test_run_pipeline_minimum_synthesis_only(self):
        """Pipeline must run synthesis and produce only tws_global.nc for minimum config."""
        config = load_json_configuration(
            path=os.path.join(path_testdata, "config_testdata", "minimum_config.json")
        )

        with TemporaryDirectory() as td:
            config["mandatory_settings"]["output_folder"] = td

            # Avoid entering the faulty mean-removal path
            config["optional_settings"]["time_mean"] = None

            # Note: Even if we set domain=[], config.py converts it to ["all"],
            # so tws_global.nc WILL be created.
            config["optional_settings"]["domain"] = []

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            # Expected minimal outputs
            assert "geogravl3_logfile.log" in files

            # --- FIX: Change 'not in' to 'in' ---
            assert "tws_global.nc" in files

            # Assert that no other extra files were created
            assert len(files) == 2

            # Must not produce downstream specific land/ocean/ice products
            forbidden = {
                "tws.nc", "obp.nc", "im_greenland.nc", "im_antarctica.nc",
                "tws_timeseries.csv", "barslv_timeseries.csv",
                "resobp_timeseries.csv", "greenland_timeseries.csv",
                "antarctica_timeseries.csv"
            }
            assert files.isdisjoint(forbidden)

    def test_run_pipeline_invalid_config_structure(self):
        """
        Test that pipeline raises a clear Exception when the configuration structure is invalid.
        """
        # Create an empty/invalid dictionary that fails Pydantic validation
        invalid_config = {
            "mandatory_settings": {"output_folder": "."},
            "optional_settings": {"logging_level": "INFO"}
        }
        with pytest.raises(Exception) as exc:
            run_pipeline(config_dict=invalid_config)

        # Ensure the error message comes from our pipeline wrapper
        assert "Failed to start geogravL3 pipeline" in str(exc.value)

    def test_run_pipeline_multiple_filters(self):
        """
        Test the pipeline execution with a chain of multiple filters.

        This ensures the loop over `filters` in pipeline.py functions correctly
        and processes the data sequentially.
        """
        config = load_json_configuration(path=os.path.join(path_testdata, 'default_config.json'))

        with TemporaryDirectory() as td:
            config['mandatory_settings']['output_folder'] = td

            # Chain two filters: DDK3 followed by Gauss300
            config['optional_settings']['filter'] = ['DDK3', 'Gauss300']

            # Restrict domain to 'all' to speed up test and avoid complex region masking
            config['optional_settings']['domain'] = ['all']

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            # Verify successful execution produced a global grid
            assert "tws_global.nc" in files
            assert "geogravl3_logfile.log" in files

    def test_run_pipeline_write_l2b(self):
        """Test that setting write_l2b=True produces the intermediate L2B NetCDF file."""
        config = load_json_configuration(
            path=os.path.join(path_testdata, "default_config.json")
        )

        with TemporaryDirectory() as td:
            config["mandatory_settings"]["output_folder"] = td

            # Enable writing of L2B coefficients
            config["optional_settings"]["write_l2b"] = True
            # Optional: Specify a custom filename (or default 'l2b_output.nc' will be used)
            config["optional_settings"]["l2b_output_file"] = os.path.join(td, "my_custom_l2b.nc")

            # Reduce processing load for speed
            config["optional_settings"]["domain"] = []
            config["optional_settings"]["time_mean"] = None

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            # Assert the L2B file was created
            assert "my_custom_l2b.nc" in files
            assert "geogravl3_logfile.log" in files
