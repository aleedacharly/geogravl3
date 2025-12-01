#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for read_BIN module in `geogravL3` package."""

import tempfile

import numpy as np
import pytest
from geogravl3.processing.shc_processing.ddk_filter import (
    unpack_blocks,
    _decode_str,
    _unpack_symmetric,
    read_BIN
)
from geogravl3.utils.utils import create_test_logger


class TestReadBin:
    """Tests for `ddk_filter read_BIN` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestReadBin class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestReadBin class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    # Tests for unpack_block
    @pytest.mark.parametrize("type", ["SYMV0___", "SYMV1___", "SYMV1___"])
    def test_symv(self, type):
        dat = {"pack1": np.array([1.0, 2.0, 3.0]), "nval1": 2}
        result = unpack_blocks(dat, type)
        assert "pack1" in result
        assert result["pack1"].shape == (3,)
        result = unpack_blocks(dat, type, unpack=True)
        # symmetric check
        assert result["mat1"].shape == (2, 2)
        assert result["mat1"][0, 1] == result["mat1"][1, 0]

    @pytest.mark.parametrize("type", ["BDSYMV0_", "BDFULLV0"])
    def test_bdsyv0(self, type):
        # Two blocks: sizes 2 and 1 → blockind cumulative = [2,3]
        dat = {
            "pack1": np.array([1, 2, 3, 4, 5, 6], dtype=float),  # upper triangle values
            "blockind": [2, 3]
        }
        result = unpack_blocks(dat, type)
        assert "pack1" in result
        assert result["pack1"].shape == (6,)

        result = unpack_blocks(dat, type, unpack=True)
        assert "mat1" in result
        # The matrix should be square of size 3
        assert result["mat1"].shape == (3, 3)

    def test_fullsqv0(self):
        dat = {"pack1": np.array([1, 2, 3, 4]), "nval1": 2}
        result = unpack_blocks(dat, "FULLSQV0")
        assert "pack1" in result
        assert result["pack1"].shape == (4,)
        result = unpack_blocks(dat, "FULLSQV0", unpack=True)
        assert "mat1" in result
        assert result["mat1"].shape == (2, 2)
        np.testing.assert_array_equal(result["mat1"], np.array([[1, 2], [3, 4]]))

    def test_no_unpack_for_unknown_type(self):
        dat = {"pack1": np.array([1, 2, 3]), "nval1": 2}
        result = unpack_blocks(dat, "UNKNOWN")
        # mat1 should not be added
        assert "mat1" not in result

    # tests for _decode_string
    def test_decode_str_simple(self, tmp_path):
        # Create a small binary file with known string
        file_path = tmp_path / "test.bin"
        data = b"ABCDEFGH"
        file_path.write_bytes(data)

        with open(file_path, "rb") as fid:
            result = _decode_str(fid, 8)
        assert result == "ABCDEFGH"

    def test_decode_str_with_trailing_nulls(self, tmp_path):
        file_path = tmp_path / "test2.bin"
        data = b"ABCD\x00\x00\x00\x00"
        file_path.write_bytes(data)
        with open(file_path, "rb") as fid:
            result = _decode_str(fid, 4)
        assert result == "ABCD"  # trailing nulls stripped

    # Tests for _unpack_symmetric
    def test_unpack_symmetric_2x2(self):
        pack = np.array([1.0, 2.0, 3.0])
        # 2x2 symmetric upper triangle: [1 2; 2 3]
        mat = _unpack_symmetric(pack, 2)
        expected = np.array([[1, 2], [2, 3]])
        np.testing.assert_array_equal(mat, expected)

    def test_unpack_symmetric_3x3(self):
        pack = np.array([1, 2, 3, 4, 5, 6])
        mat = _unpack_symmetric(pack, 3)
        expected = np.array([[1, 2, 3], [2, 4, 5], [3, 5, 6]])
        np.testing.assert_array_equal(mat, expected)

    # Tests for read_BIN
    def test_read_bin_minimal(self):
        # Create a temporary binary file
        with tempfile.NamedTemporaryFile() as f:
            # --- Write version (8 bytes), type (8 bytes), descr (80 bytes) ---
            f.write(b"V1      ")  # version
            f.write(b"SYMV0___")  # type
            f.write(b"D" * 80)  # description

            # --- Write metaint (6 int32) ---
            metaint = np.array([0, 0, 0, 0, 3, 0], dtype=np.int32)
            f.write(metaint.tobytes())

            # --- Write pack1 (3 float64) ---
            pack1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
            pack1.tofile(f)

            f.flush()
            f.seek(0)

            # Now read using read_BIN
            dat = read_BIN(logger=self.logger, ifile=f.name)

            # Check results
            assert dat["version"].startswith("V1")
            assert dat["type"] == "SYMV0___"
            assert "pack1" in dat
            np.testing.assert_array_equal(dat["pack1"], np.array([1.0, 2.0, 3.0], dtype=np.float64))

    @pytest.mark.parametrize("dtype", ["SYMV1___", "SYMV2___", "BDSYMV0_", "BDFULLV0", "FULLSQV0"])
    def test_read_bin_types_exist(self, tmp_path, dtype):
        # We only check that pack1 is read; vec1/vec2 optional
        file_path = tmp_path / f"{dtype}.bin"
        header = b"V1      " + dtype.encode().ljust(8, b" ") + b"D" * 80
        metaint = np.array([0, 0, 0, 0, 3, 0], dtype=np.int32).tobytes()
        pack1 = np.array([1.0, 2.0, 3.0], dtype=np.float64).tobytes()
        file_path.write_bytes(header + metaint + pack1)
        dat = read_BIN(logger=self.logger, ifile=file_path)

        assert dat["version"].startswith("V1")
        assert dat["type"].strip() == dtype.strip()
        assert "pack1" in dat

    def test_read_bin_invalid_file(self):
        # Tests that an Error is raised if some other file is provided
        filename = "non_existent_file.bin"
        with pytest.raises(RuntimeError):
            read_BIN(logger=self.logger, ifile=filename)
