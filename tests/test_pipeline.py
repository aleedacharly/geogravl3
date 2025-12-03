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
import datetime as dt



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

    def test_pipeline_skips_preprocessing_with_l2b_flag(self, tmp_path):
        """Pipeline must skip preprocessing when read_l2b_output=True."""
    
        from geogravl3.io.writers import write_spherical_harmonic_coefficients_to_netcdf
        from geogravl3.datamodels.shc import SHObject
        from geogravl3.config.config import Config
    
        # Prepare a compact L2B file
        cnm = np.array([[1.0, 0.0], [2.0, 3.0]])
        snm = np.array([[0.0, 0.0], [4.0, 5.0]])
        sh_list = [
            SHObject(logger=self.logger, date=dt.date(2020, 1, 1), cnm=cnm, snm=snm)
        ]
    
        l2b_file = tmp_path / "l2b_input.nc"
        write_spherical_harmonic_coefficients_to_netcdf(
            logger=self.logger,
            filename=str(l2b_file),
            spherical_harmonic_objects=sh_list,
        )
    
        # Load config as dict
        config = load_json_configuration(os.path.join(path_testdata, "default_config.json"))
        config["mandatory_settings"]["output_folder"] = str(tmp_path)
        config["optional_settings"]["read_l2b_output"] = True
        config["optional_settings"]["write_l2b_output"] = False
        config["optional_settings"]["l2b_input_file"] = str(l2b_file)
    
        # Convert to validated Config object, then back to dict
        cfg = Config(**config)
        cfg = cfg.model_dump()
    
        run_pipeline(config_dict=cfg)
    
        output_files = {f.name for f in Path(tmp_path).iterdir() if f.is_file()}
    
        assert "l2b_spherical_harmonic_coefficients.nc" not in output_files
        assert any(name.endswith(".nc") for name in output_files)
        assert "geogravl3_logfile.log" in output_files


    def test_pipeline_writes_l2b_output(self, tmp_path):
        """Pipeline must write L2B compact file when write_l2b_output=True."""
    
        from geogravl3.config.config import Config
    
        config = load_json_configuration(os.path.join(path_testdata, "default_config.json"))
        config["mandatory_settings"]["output_folder"] = str(tmp_path)
        config["optional_settings"]["write_l2b_output"] = True
        config["optional_settings"]["read_l2b_output"] = False
    
        cfg = Config(**config)
        cfg = cfg.model_dump()
    
        run_pipeline(config_dict=cfg)
    
        files = {f.name for f in Path(tmp_path).iterdir() if f.is_file()}
    
        assert "l2b_spherical_harmonic_coefficients.nc" in files
        assert any(name.endswith(".nc") for name in files)

    def test_pipeline_l2b_round_trip(self, tmp_path):
        """Ensure L2B write then read round-trip works."""
    
        from geogravl3.config.config import Config
    
        # First run: write L2B
        config = load_json_configuration(os.path.join(path_testdata, "default_config.json"))
        config["mandatory_settings"]["output_folder"] = str(tmp_path)
        config["optional_settings"]["write_l2b_output"] = True
        config["optional_settings"]["read_l2b_output"] = False
    
        cfg = Config(**config)
        cfg = cfg.model_dump()
        run_pipeline(config_dict=cfg)
    
        l2b_path = tmp_path / "l2b_spherical_harmonic_coefficients.nc"
        assert l2b_path.exists()
    
        # Second run: read L2B
        config["optional_settings"]["read_l2b_output"] = True
        config["optional_settings"]["l2b_input_file"] = str(l2b_path)
    
        cfg = Config(**config)
        cfg = cfg.model_dump()
        run_pipeline(config_dict=cfg)
    
        files = {f.name for f in Path(tmp_path).iterdir() if f.is_file()}
    
        assert any(name.endswith(".nc") for name in files)
