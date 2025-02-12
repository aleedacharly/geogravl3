# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Main module."""

from config import Config


def startPipeline(*, config_dict: dict):
    try:
        config_dict = Config(**config_dict).model_dump(by_alias=True)

        print(config_dict)
    except Exception as e:
        raise Exception(f"Failed to run S2Downloader main process => {e}") from e
