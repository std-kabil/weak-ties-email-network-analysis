"""Shared paths, logging, serialization, and statistical helpers."""
from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT_PROCESSED = ROOT / "outputs" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
LOGS = ROOT / "outputs" / "logs"
SEED = 42


def ensure_dirs() -> None:
    for path in (RAW, PROCESSED, OUT_PROCESSED, TABLES, FIGURES, LOGS):
        path.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    ensure_dirs()
    logger = logging.getLogger("weak_ties")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh = logging.FileHandler(LOGS / "pipeline.log", mode="w")
        sh = logging.StreamHandler()
        fh.setFormatter(fmt)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_csv(df: pd.DataFrame, filename: str, index: bool = False) -> Path:
    path = TABLES / filename
    df.to_csv(path, index=index)
    return path


def write_json(obj: object, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def odds_ratio_ci(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Return Haldane-corrected odds ratio and Wald 95% CI for [[a,b],[c,d]]."""
    vals = np.array([a, b, c, d], dtype=float)
    if np.any(vals == 0):
        vals += 0.5
    aa, bb, cc, dd = vals
    ratio = (aa * dd) / (bb * cc)
    se = math.sqrt(sum(1 / vals))
    return ratio, math.exp(math.log(ratio) - 1.96 * se), math.exp(math.log(ratio) + 1.96 * se)

