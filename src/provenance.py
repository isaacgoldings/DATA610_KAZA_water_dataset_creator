"""Provenance sidecar JSON written next to every output.

Earth Engine computation leaves no local trace and the catalog can change, so
each output records what produced it: collection IDs, windows, thresholds,
grid, label file hash, client version and run time.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import ee

from .composites import CS_PLUS_ID, S1_ID, S2_ID
from .features import ALPHAEARTH_ID, month_windows, season_window


def file_sha256(path: str) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_provenance(out_path: str, cfg: dict, grid: dict, **extra) -> str:
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "earthengine_api_version": ee.__version__,
        "collections": {
            "sentinel2": S2_ID,
            "cloud_mask": CS_PLUS_ID,
            "sentinel1": S1_ID,
            "alphaearth": ALPHAEARTH_ID,
        },
        "study_year": cfg["study_year"],
        "season_windows": {s: season_window(cfg, s) for s in cfg["seasons"]},
        "month_windows": month_windows(cfg),
        "sentinel2": cfg["sentinel2"],
        "sentinel1": cfg["sentinel1"],
        "grid": {k: grid[k] for k in ("crs", "res", "transform", "width", "height")},
        "labels": {
            "path": cfg["labels"]["path"],
            "sha256": file_sha256(cfg["labels"]["path"]),
            "classes": cfg["labels"]["classes"],
        },
        "aoi": cfg["aoi"],
        "sampling": cfg["sampling"],
        **extra,
    }
    sidecar = os.path.splitext(out_path)[0] + ".json"
    with open(sidecar, "w") as fh:
        json.dump(record, fh, indent=2, default=str)
    return sidecar
