#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for downloads.generate_resources_manifest module  in `geogravL3` package."""

import os
from tempfile import TemporaryDirectory
import json

from geogravl3.data_downloads.generate_resources_manifest import build_manifest


class TestBuildManifest:
    """Tests for downloads.generate_resources_manifest module."""

    def test_build_manifest(self):
        with TemporaryDirectory() as td:
            p_out = os.path.join(td, 'resources_manifest.json')
            build_manifest(path_out=p_out)
            assert os.path.isfile(p_out)

            with open(p_out, "r", encoding="utf-8") as f:
                manifest = json.loads(f.read())

            assert isinstance(manifest, dict)
            assert manifest
