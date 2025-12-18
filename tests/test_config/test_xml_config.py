#!/usr/bin/env python

# SPDX-License-Identifier: GPL
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for xml_config module."""

import os
import tempfile
from pathlib import Path

import pytest

from geogravl3.config.xml_config import load_xml_configuration
from tests import path_testdata


# --- Helpers ---
def write_temp_xml(content: str) -> Path:
    """Write XML content to a temporary file and return its path."""
    fd, path = tempfile.mkstemp(suffix=".xml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return Path(path)


class TestXmlConfig:
    """Tests for `xlm_config` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestXmlConfig class")

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestXmlConfig class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_load_xml_configuration(self):
        config = load_xml_configuration(os.path.join(path_testdata, "default_config.xml"))
        # Basic checks
        assert (Path(config["mandatory_settings"]["input_folder"]).resolve() ==
                Path(os.path.join(path_testdata, 'io_testdata', "GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered")).resolve())
        assert (Path(config["mandatory_settings"]["output_folder"]).resolve() ==
                Path(os.path.abspath(os.path.join(path_testdata, '..', '..', "tests/output"))).resolve())
        assert config["optional_settings"]["filter"] == ["DDK3"]
        assert config["optional_settings"]["earthquake"] == ["2004", "2010", "2011", "2025"]
        assert config["optional_settings"]["domain"] == ["land", "ocean", "greenland"]
        assert config["optional_settings"]["logging_level"] == "INFO"

    def test_missing_file(self):
        """Test that loading a missing XML configuration file raises an error."""
        with pytest.raises(OSError, match="does not exist"):
            load_xml_configuration("non_existent_config.xml")

    def test_malformed_xml(self):
        """Test that loading a malformed XML configuration file raises an error."""
        bad_xml_content = """
        <config>
            <mandatory_settings>
                <input_folder>tests/data/input</input_folder>
                <!-- Missing closing tags below -->
        """
        xml_path = write_temp_xml(bad_xml_content)

        with pytest.raises(OSError) as excinfo:
            load_xml_configuration(xml_path)
        assert "Failed to parse XML" in str(excinfo.value)

    def test_invalid_config(self, tmp_path):
        """Test that loading an invalid XML configuration file raises an error."""
        # invalid: logging_level not in allowed enum
        invalid_xml = """
        <config>
            <mandatory_settings>
                <input_folder>tests/data/input</input_folder>
                <output_folder>tests/output</output_folder>
            </mandatory_settings>
            <optional_settings>
                <logging_level>INVALID_LEVEL</logging_level>
            </optional_settings>
        </config>
        """
        xml_path = write_temp_xml(invalid_xml)

        with pytest.raises(ValueError):
            load_xml_configuration(xml_path)
