# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Top-level package for os_l3_publication."""

__author__ = """ "Eva Boergens" """
__email__ = "boergens@gfz.de"

from .version import __version__
from .pipeline import run_pipeline

__all__ = [
    "__version__",
    "run_pipeline"
]
