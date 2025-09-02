# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for sh synthesis function of `os_l3_publication` package."""
import os

import numpy as np
import pytest

from os_l3_publication.config import load_configuration
from os_l3_publication.io import read_grid_definition, read_load_love_numbers, read_nc
from os_l3_publication.sh_synthesis import sh_synthesis


class TestShSynthesis:
    """Tests for `sh_synthesis` function."""
    root_path = None
    config_file = None
    configuration = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestIO class")
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

        cls.config_file = os.path.abspath(f"{cls.root_path}tests/test_data/default_config.json")
        cls.configuration = load_configuration(path=cls.config_file)

        # Set up resources before tests.
        folder_name = 'tests/test_data/'
        file_name = os.path.join(folder_name, "GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300.sh.nc")
        gridfile = cls.configuration["optional_settings"]["grid"]
        cls.sample_gridinfo = read_grid_definition(file_name=gridfile)
        lovefile = cls.configuration["optional_settings"]["love_numbers"]
        cls.sample_love_numbers = read_load_love_numbers(file_name=lovefile)
        cls.lmax = int(cls.configuration["optional_settings"]["max_degree"])
        cls.spherical_surface = cls.configuration["optional_settings"]["reference_surface"]

        coeff = read_nc(file_name)
        shm_obj = coeff["SHM"]  # dict mit "value" und "attributes"
        shm = np.array(shm_obj["value"])  # hole die eigentlichen Daten
        shm = shm.ravel()

        lmax = cls.lmax
        n = (lmax + 1) * (lmax + 2) // 2

        re = shm[:n]
        im = shm[n:]

        shc = np.zeros((lmax + 1, lmax + 1, 2), dtype=np.float64)

        rows, cols = np.tril_indices(lmax + 1)

        # real
        shc[rows, cols, 0] = re

        # img
        mask = cols > 0
        shc[rows[mask], cols[mask], 1] = im

        cls.shc = shc

        # ----------------------------

    @classmethod
    def teardown_class(cls):
        """Clean up resources after tests."""
        pass

    def setup_method(self, method):
        """Set up before each test."""
        pass

    def teardown_method(self, method):
        """Tear down after each test."""
        pass

    def test_sh_synthesis_valid_outputs(self):
        """Test valid output dimensions of the sh_synthesis function."""
        global_grid = sh_synthesis(
            shc=self.shc,
            gridinfo=self.sample_gridinfo,
            love_numbers=self.sample_love_numbers,
            l_max=self.lmax,
            ref_surface="spherical"
        )
        # Check that the result is a numpy array
        assert isinstance(global_grid, np.ndarray)
        # Check the output dimensions
        assert global_grid.shape == (self.sample_gridinfo["xsize"], self.sample_gridinfo["ysize"])



