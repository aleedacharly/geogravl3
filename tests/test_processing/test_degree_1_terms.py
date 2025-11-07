# tests/test_degree_1_terms.py

import logging
import os
import re
from datetime import date, datetime

import numpy as np
import pytest

from os_l3_publication.datamodels.grids import Grid2DObject
from os_l3_publication.datamodels.shc import SHObject
from os_l3_publication.io.readers import read_mask, read_load_love_numbers, read_shnc_coeff_2_SHObject
from os_l3_publication.processing.shc_processing.degree_1_terms import estimate_degree1_sh
from .. import path_testdata, path_resources


class TestEstimateDegree1SH:
    """Tests for the `estimate_degree1_sh` function."""

    @classmethod
    def setup_class(cls):
        cls.logger = logging.getLogger("test_logger")
        cls.logger.setLevel(logging.INFO)

        # Generate data for testing
        cls.lmax = 45
        file_name = os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia.sh.nc")
        cls.shc = read_shnc_coeff_2_SHObject(logger=cls.logger, filename=file_name, variable_name='SHM')
        file_name = os.path.join(path_resources, 'masks',
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc')
        cls.lomask = read_mask(file_name)
        file_name = os.path.join(path_resources, 'love', 'Load_Love2_CF.dat')
        cls.love_numbers = read_load_love_numbers(file_name=file_name)
        cls.n_it = 5
        cls.buf = 200
        cls.case = "one"

    def test_result_structure(self):
        """Test if `estimate_degree1_sh` returns a list of NumPy arrays and the expected values."""

        result = estimate_degree1_sh(
            logger=self.logger,
            sh_objects=self.shc,
            lomask=self.lomask,
            lmax=self.lmax,
            love_numbers=self.love_numbers,
            n_it=self.n_it,
            buf=200,
         )
        assert isinstance(result, np.ndarray), "The result should be a list."
        for elem in result:
            assert isinstance(elem, np.ndarray), "Each element of results should be a NumPy array."
        assert len(result) == 3
        assert len(result[0]) == self.n_it
        d1 = result[:, self.n_it-1]
        expected = np.array([[ 4.41350656e-11,  8.38946820e-11, -1.78037977e-10]])
        assert np.allclose(d1, expected, atol=10**-11)

    def test_invalid_lmax(self):
        """Test if function raises an error for invalid lmax values."""
        with pytest.raises(ValueError):
            estimate_degree1_sh(
                logger=self.logger,
                sh_objects=self.shc,
                lomask=self.lomask,
                lmax=-1,  # Invalid lmax
                love_numbers=self.love_numbers,
                n_it=self.n_it,
                buf=self.buf,
            )

    def test_invalid_buffer(self):
        """Test if function raises an error for negative buffer values."""
        with pytest.raises(ValueError):
            estimate_degree1_sh(
                logger=self.logger,
                sh_objects=self.shc,
                lomask=self.lomask,
                lmax=self.lmax,
                love_numbers=self.love_numbers,
                n_it=self.n_it,
                buf=-10,  # Invalid buffer
            )


