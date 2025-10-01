# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Config module for os_l3_publication containing configuration classes, functions, and templates."""

from .config import Config, load_configuration, check_configuration, path_testdata, path_resources

__all__ = ["Config", "load_configuration", "check_configuration", "path_testdata", "path_resources"]
