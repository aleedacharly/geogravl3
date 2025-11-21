#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for utils.downloads module  in `geogravL3` package."""

import os
from tempfile import TemporaryDirectory
from logging import getLogger, INFO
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

    def test_download_skipped_in_repo(self, caplog):
        logger = getLogger('test_downloads')
        caplog.set_level(INFO, logger='test_downloads')

        download_resources(logger=logger)

        assert any(
            "Using local repository resources;" in msg
            for msg in [record.message for record in caplog.records]
        )
