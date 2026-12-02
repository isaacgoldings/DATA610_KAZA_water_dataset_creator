"""Load and check the central YAML configuration (``config/config.yaml``)."""
from __future__ import annotations

import os
from datetime import date

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "config", "config.yaml")


def _abs(path: str | None) -> str | None:
    if path is None or os.path.isabs(path):
        return path
    return os.path.join(REPO_ROOT, path)


def load_config(path: str | None = None) -> dict:
    """Read the config, resolve relative paths, and validate the season windows."""
    with open(path or DEFAULT_CONFIG_PATH, "r") as fh:
        cfg = yaml.safe_load(fh)

    cfg["outputs"]["data_dir"] = _abs(cfg["outputs"]["data_dir"])
    cfg["aoi"]["path"] = _abs(cfg["aoi"].get("path"))
    cfg["labels"]["path"] = _abs(cfg["labels"].get("path"))

    if not cfg["aoi"].get("path") and not cfg["aoi"].get("bbox"):
        raise ValueError("config: set aoi.path or aoi.bbox")

    year = cfg["study_year"]
    for name, season in cfg["seasons"].items():
        month, day = (int(x) for x in season["center"].split("-"))
        date(year, month, day)  # raises on an invalid date
        if month not in season["months"]:
            raise ValueError(
                f"config: seasons.{name}.center {season['center']} is outside "
                f"its months {season['months']}"
            )
    return cfg


def data_path(cfg: dict, *parts: str) -> str:
    """Path under the configured data directory (parent dirs created)."""
    path = os.path.join(cfg["outputs"]["data_dir"], *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def run_tag(cfg: dict) -> str:
    """``<aoi_name>_<year>``, used in output filenames."""
    return f"{cfg['aoi']['name']}_{cfg['study_year']}"
