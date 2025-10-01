# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Config module for os_l3_publication containing configuration classes, functions, and templates."""

import os

from .config import Config, load_configuration, check_configuration

path_resources = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "resources"))
path_testdata = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tests", "test_data"))
