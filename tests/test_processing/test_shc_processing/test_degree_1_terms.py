# tests/test_degree_1_terms.py

import logging
import os

import numpy as np
import pytest

from geogravl3.datamodels.shc import SHObject
from geogravl3.io.readers import read_mask, read_load_love_numbers, read_shnc_coeff_2_SHObject
from geogravl3.processing.shc_processing.degree_1_terms import estimate_degree1_sh
from tests import path_testdata, path_resources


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
        """Test if `estimate_degree1_sh` returns a NumPy array and the expected values."""

        list_shc, cs1 = estimate_degree1_sh(
            logger=self.logger,
            sh_objects=self.shc,
            lomask=self.lomask,
            lmax=self.lmax,
            love_numbers=self.love_numbers,
            n_it=self.n_it,
            buf=200,
         )
        assert isinstance(cs1, np.ndarray), "The cs1 should be a NumPy array."
        assert len(cs1) == 3
        assert isinstance(list_shc, list)
        assert isinstance(list_shc[0], SHObject)
        assert len(list_shc) == 1
        d1 = cs1[:, 0]
        expected = np.array([[4.41350656e-11,  8.38946820e-11, -1.78037977e-10]])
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
