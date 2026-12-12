"""Idempotent downloader and gzip decompressor for SNAP Email-Eu-core."""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import requests

from .utils import RAW

URLS = {
    "email-Eu-core.txt": "https://snap.stanford.edu/data/email-Eu-core.txt.gz",
    "email-Eu-core-department-labels.txt": "https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz",
    "email-Eu-core-temporal.txt": "https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz",
}


def download_all(logger) -> dict[str, Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename, url in URLS.items():
        target = RAW / filename
        archive = RAW / f"{filename}.gz"
        if target.exists() and target.stat().st_size > 0:
            logger.info("Using existing %s", target)
            paths[filename] = target
            continue
        if not archive.exists() or archive.stat().st_size == 0:
            logger.info("Downloading %s", url)
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with archive.open("wb") as out:
                    shutil.copyfileobj(response.raw, out)
        logger.info("Decompressing %s", archive)
        with gzip.open(archive, "rb") as source, target.open("wb") as out:
            shutil.copyfileobj(source, out)
        paths[filename] = target
    return paths

