# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Module to download the files needed for geogravL3 which cannot be included in the package."""

import urllib.request
from logging import Logger
from pathlib import Path
import json

from .hashing import md5_file

cache_dir = Path.home() / ".cache" / "geogravl3"


def download_resources(dir_output: Path | str = cache_dir,
                       logger: Logger | None = None
                       ) -> Path:
    """Download resource files required for running geogravl3.

    Args:
        dir_output (Path | str): directory where to store the downloaded files
        logger (Logger | None): logger to use for status messages

    Returns:
        Path: Path to the local cache directory containing the resources.
    """
    dir_output = Path(dir_output)

    # Load manifest stored in the package
    manifest_path = Path(__file__).with_name("resources_manifest.json")
    manifest = json.loads(manifest_path.read_text())

    base_url = manifest["base_url"]
    files = manifest["files"]

    dir_output.mkdir(parents=True, exist_ok=True)

    if logger:
        logger.info("Downloading geogravL3 resource files.")

    downloaded_count = 0

    for relpath, checksum in files.items():
        algo, expected_md5 = checksum.split(":")
        out_path = dir_output / relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)

        needs_download = (
            not out_path.exists()
            or md5_file(out_path) != expected_md5
        )

        if needs_download:
            url = base_url + relpath
            if logger:
                logger.debug(f"Downloading {relpath} from {url}")

            success = False

            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(url, out_path)
                except Exception:
                    continue

                if not out_path.exists():
                    continue

                if md5_file(out_path) == expected_md5:
                    success = True
                    downloaded_count += 1
                    break

            if not out_path.exists():
                if logger:
                    logger.warning(
                        f"File {relpath} does not exist after 3 download attempts."
                    )
                raise FileNotFoundError(
                    f"Download of {relpath} failed after 3 attempts. "
                    f"Please download manually from {url} to {dir_output}."
                )

            if not success:
                if logger:
                    logger.warning(
                        f"Checksum mismatch for {relpath} after 3 download attempts."
                    )
                raise ValueError(
                    f"Downloaded file {relpath} is corrupted after 3 attempts. "
                    f"Please download manually from {url} to {dir_output}. "
                    f"Otherwise, geogravL3 will fail at runtime."
                )

        else:
            if logger:
                logger.debug(f"{relpath} already present and valid.")

    if logger:
        if downloaded_count == 0:
            logger.info("All files were already present and valid.")
        else:
            logger.info(f"Downloaded {downloaded_count} file(s).")

    return dir_output
