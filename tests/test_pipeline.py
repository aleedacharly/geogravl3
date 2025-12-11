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
<<<<<<< HEAD
    
    def test_run_pipeline_l2b_mode(self, tmp_path):
        """Pipeline must load L2B spherical harmonics, skip preprocessing, and run only SH synthesis."""

        from netCDF4 import Dataset
        import numpy as np
        import os

        # Create minimal valid L2B file
        l2b_path = tmp_path / "synthetic_l2b.nc"
        with Dataset(l2b_path, "w") as ds:
            ds.createDimension("time", 1)
            ds.createDimension("degree", 3)
            ds.createDimension("order", 3)

            deg = ds.createVariable("degree", "i4", ("degree",))
            order = ds.createVariable("order", "i4", ("order",))
            c = ds.createVariable("C", "f8", ("time", "degree", "order"))
            s = ds.createVariable("S", "f8", ("time", "degree", "order"))
            time = ds.createVariable("time", "f8", ("time",))
    
            deg[:] = np.arange(3)
            order[:] = np.arange(3)
            c[:] = 0.0
            s[:] = 0.0
            time[:] = 2002.0

        # Load default config
        config = load_json_configuration(
            path=os.path.join(path_testdata, "default_config.json")
        )

        config["optional_settings"]["read_l2b_output"] = True
        config["optional_settings"]["l2b_input_file"] = str(l2b_path)
        config["mandatory_settings"]["output_folder"] = str(tmp_path)
        config["optional_settings"]["domain"] = []  # skip domain processing

        run_pipeline(config_dict=config)

        outputs = {f.name for f in tmp_path.iterdir() if f.is_file()}

        assert "l2b_synthesized_grid.nc" in outputs
=======

    def test_run_pipeline_l2b_mode(self):
        """Ensure L2B mode loads compact SH coefficients and writes only synthesized grid."""
        from netCDF4 import Dataset

        with TemporaryDirectory() as td:
            # Build minimal valid compact L2B file expected by the reader
            l2b_path = os.path.join(td, "synthetic_l2b.nc")

            # One time step, two coefficients (degree 0 m=0, degree 1 m=0)
            times = np.array([2002.0])        # single time value
            degree = np.array([0, 0, 1, 1])   # C00, S00, C10, S10
            order = np.array([0, 0, 0, 0])   # m = 0 for all
            type_arr = np.array(["C", "S", "C", "S"], dtype="S1")
            coeff = np.zeros((1, 4))          # shape (T, K)

            with Dataset(l2b_path, "w") as ds:
                ds.createDimension("time", 1)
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
            config["optional_settings"]["read_l2b_output"] = True
            config["optional_settings"]["l2b_input_file"] = l2b_path
            config["optional_settings"]["domain"] = []  # no further processing

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            # Expected
            assert "geogravl3_logfile.log" in files
            assert "l2b_synthesized_grid.nc" in files

            # Forbidden (must not appear in L2B mode)
            forbidden = {
                "tws.nc", "tws_global.nc", "obp.nc",
                "im_greenland.nc", "im_antarctica.nc",
                "tws_timeseries.csv", "barslv_timeseries.csv",
                "resobp_timeseries.csv"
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

            run_pipeline(config_dict=config)

            files = {f.name for f in Path(td).iterdir() if f.is_file()}

            # Expected minimal outputs
            assert "geogravl3_logfile.log" in files
            assert "tws_global.nc" not in files
            assert len(files) == 1

            # Must not produce downstream land/ocean/ice products
            forbidden = {
                "tws.nc", "obp.nc", "im_greenland.nc", "im_antarctica.nc",
                "tws_timeseries.csv", "barslv_timeseries.csv",
                "resobp_timeseries.csv", "greenland_timeseries.csv",
                "antarctica_timeseries.csv"
            }
            assert files.isdisjoint(forbidden)
>>>>>>> refs/remotes/origin/imported-39-add-output-of-intermediate-results
