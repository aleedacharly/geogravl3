# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Main module."""

from os_l3_publication.config import Config


def start_pipeline(*, config_dict: dict):
    """
    Start the pipeline process using the provided configuration dictionary.

    Args:
        config_dict (dict): A dictionary containing the configuration data required for the pipeline.

    The function performs the following tasks:
    1. Validates and processes the configuration dictionary using the `Config` class.
    2. Dumps the processed configuration for debugging or logging purposes.

    Raises:
        Exception: If there is an error during configuration validation or pipeline initialization.
                   The raised exception includes the original error message.

    Side Effects:
        - Prints the processed configuration dictionary to the console.

    Example:
        ```
        start_pipeline(config_dict={"key1": "value1", "key2": "value2"})
        ```
    """
    try:
        config_dict = Config(**config_dict).model_dump(by_alias=True)

        print(config_dict)
    except Exception as e:
        raise Exception(f"Failed to run S2Downloader main process => {e}") from e
