# tests/test_degree_1_terms.py

import logging
import os
import re
from datetime import date, datetime

import numpy as np
import pytest

from os_l3_publication.datamodels.grids import Grid2DObject
from os_l3_publication.datamodels.shc import SHObject
from os_l3_publication.io.readers import read_mask, read_load_love_numbers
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
        file_name = os.path.join(path_testdata, "processing_testdata", "deg1_input.nc")
        cls.sh_object = read_gfz_shm_ascii(path=file_name, lmax=cls.lmax)
        file_name = os.path.join(path_resources, 'masks',
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc')
        cls.lomask = read_mask(file_name)
        cls.lomask.grid = np.where(cls.lomask.grid, 1.0, 0.0)
        file_name = os.path.join(path_testdata, "processing_testdata", "LoadLove_PG_CF_oct.dat")
        cls.love_numbers = read_load_love_numbers(file_name=file_name)
        cls.love_numbers['k'][0] = 0
        cls.love_numbers['k'][1] = 0.021
        cls.n_it = 5
        cls.buf = 200
        cls.case = "one"

    def test_result_structure(self):
        """Test if `estimate_degree1_sh` returns a list of NumPy arrays."""
        data_oc_mask = read_octave_ascii_mat(os.path.join(path_testdata, "processing_testdata", "oc_mask_000_200_500"))
        oc_mask_200 = data_oc_mask[200]
        oc_mask_200 = np.where(oc_mask_200 == 0, 1.0, 0.0)
        lo_mask = Grid2DObject(grid=oc_mask_200, lon=np.arange(0, 361), lat=np.arange(-90, 91))

        sh_object = [self.sh_object]
        result = estimate_degree1_sh(
            logger=self.logger,
            sh_objects=sh_object,
            lomask=lo_mask,
            lmax=self.lmax,
            love_numbers=self.love_numbers,
            n_it=self.n_it,
            buf=0,
            case=self.case,
        )
        assert isinstance(result, np.ndarray), "The result should be a list."
        for elem in result:
            assert isinstance(elem, np.ndarray), "Each element of results should be a NumPy array."
        assert len(result) == 3
        assert len(result[0]) == self.n_it
        d1 = result[:, self.n_it-1]
        expected = np.array([-8.95462832735541E-10, -1.63035209116911E-10, 3.25362257962999E-10])
        np.testing.assert_array_almost_equal(d1, expected, decimal=10)

    def test_invalid_lmax(self):
        """Test if function raises an error for invalid lmax values."""
        sh_object = [self.sh_object]
        with pytest.raises(ValueError):
            estimate_degree1_sh(
                logger=self.logger,
                sh_objects=sh_object,
                lomask=self.lomask,
                lmax=-1,  # Invalid lmax
                love_numbers=self.love_numbers,
                n_it=self.n_it,
                buf=self.buf,
                case=self.case
            )

    def test_invalid_buffer(self):
        """Test if function raises an error for negative buffer values."""
        sh_object = [self.sh_object]
        with pytest.raises(ValueError):
            estimate_degree1_sh(
                logger=self.logger,
                sh_objects=sh_object,
                lomask=self.lomask,
                lmax=self.lmax,
                love_numbers=self.love_numbers,
                n_it=self.n_it,
                buf=-10,  # Invalid buffer
                case=self.case
            )


def read_gfz_shm_ascii(path: str, lmax: int) -> SHObject:
    """
    Read GFZ RL06.* GSM ASCII (SHM-like) with a YAML header and data rows like:
    GRCOF2  degree  order  Clm  Slm  Clm_sigma  Slm_sigma  t_begin  t_end  flags [comment]
    Returns fully-normalized cnm/snm arrays (zeros where undefined).
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # 1) Find end of header
    i = 0
    while i < len(lines) and "# End of YAML header" not in lines[i]:
        i += 1
    if i == len(lines):
        raise ValueError("End of YAML header marker not found.")
    data_start = i + 1
    header_text = "".join(lines[:data_start])

    data_rows = []
    for line in lines[data_start:]:
        if not line.strip():
            continue
        # Expect: GRCOF2 degree order Clm Slm ...
        parts = line.split()
        if len(parts) < 5:
            continue
        if parts[0] != "GRCOF2":
            continue
        try:
            degree = int(parts[1])
            order = int(parts[2])
            Clm = float(parts[3].replace("D", "E"))
            Slm = float(parts[4].replace("D", "E"))
        except Exception:
            continue
        data_rows.append((degree, order, Clm, Slm))

    # 5) Allocate and fill
    cnm = np.zeros((lmax + 1, lmax + 1), dtype=float)
    snm = np.zeros_like(cnm)

    for degree, order, Clm, Slm in data_rows:
        if degree <= lmax and order <= lmax:
            cnm[degree, order] = Clm
            if order > 0:
                snm[degree, order] = Slm   # S(degree,0) is zero by definition

    # 6) Extract a date string (optional, fall back to header range)
    # Try to read time_coverage_start/end from header
    # --- Parse the time_coverage_start date to datetime.date
    start_m = re.search(r"time_coverage_start\s*:\s*([0-9T:\.\-]+)", header_text)
    date_obj = date.today()  # fallback
    if start_m:
        t = start_m.group(1)
        # Try several expected formats
        for fmt in ("%Y-%order-%dT%H:%M:%S.%f", "%Y-%order-%dT%H:%M:%S", "%Y-%order-%d", "%Y%order%d.%H%M"):
            try:
                date_obj = datetime.strptime(t, fmt).date()
                break
            except ValueError:
                continue

    return SHObject(date=date_obj, cnm=cnm, snm=snm)


def read_octave_ascii_mat(filename):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f.readlines()]

    data = {}
    key = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        grid = np.zeros((181, 361))
        if line == '# columns: 361':
            i += 1
            j = i
            ii = 0
            for j in range(i, i + 181):
                line = lines[j]
                grid[ii, :] = np.array([int(li) for li in line.split()])
                ii += 1
            data[key] = grid
            i = j + 1
            if key == 0:
                key = 200
            elif key == 200:
                key = 500
        else:
            i += 1
    return data
