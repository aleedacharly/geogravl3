#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for data_downloads.generate_resources_manifest module  in `geogravL3` package."""

import os
from tempfile import TemporaryDirectory
import json
from pathlib import Path

from geogravl3.data_downloads.generate_resources_manifest import build_manifest
from .. import repo_path


class TestBuildManifest:
    """Tests for data_downloads.generate_resources_manifest module."""

    def test_build_manifest(self):
        with TemporaryDirectory() as td:
            p_out = os.path.join(td, 'resources_manifest.json')
            build_manifest(path_out=p_out)
            assert os.path.isfile(p_out)

            with open(p_out, "r", encoding="utf-8") as f:
                manifest = json.loads(f.read())

            assert isinstance(manifest, dict)
            assert manifest

    def test_resources_manifest_up_to_date(self):
        repo_manifest_path = Path(repo_path[0]) / "data_downloads" / "resources_manifest.json"

        with TemporaryDirectory() as td:
            temp_manifest_path = Path(td) / "resources_manifest_temp.json"
            build_manifest(path_out=temp_manifest_path)
            repo_manifest = json.loads(repo_manifest_path.read_text())
            temp_manifest = json.loads(temp_manifest_path.read_text())

        # Compare the freshly generated manifest with the one in the repo
        assert repo_manifest == temp_manifest, (
            "resources_manifest.json in the repository is out of date. "
            "Run 'make resources_manifest' to update it."
        )
