#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for utils.downloads module  in `geogravL3` package."""

import os
from tempfile import TemporaryDirectory
from logging import getLogger
from glob import glob

from geogravl3.downloads.downloads import download_resources


class TestDownloads:
    """Tests for utils.downloads module."""

    def test_download_resources(self):
        with (TemporaryDirectory() as td):
            # download files
            download_resources(td, getLogger('test_downloads'))
            assert glob(os.path.join(td, "**/*"))

            # cover the case of already downloaded files
            download_resources(td, getLogger('test_downloads'))
