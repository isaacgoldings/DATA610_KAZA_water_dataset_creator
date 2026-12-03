#!/usr/bin/env python
"""Download wall-to-wall rasters of all three input sets for the demo tile.

Used to draw a prediction map for the presentation. The tile is the part of the
label grid covering ``demo.bbox``, so it lines up pixel for pixel with labels.

Output: data/demo/<aoi>_<year>/{twodate,monthly,alphaearth,labels}.tif
        (float32, nodata -9999, band descriptions = column names in the tables)

Usage:
    python scripts/04_download_demo_tile.py
    python scripts/04_download_demo_tile.py --sets twodate alphaearth
"""
import _bootstrap  # noqa: F401

import argparse
import os
import sys

import rasterio
from rasterio.windows import Window

from src.aoi import aoi_ee_geometry
from src.config import data_path, load_config, run_tag
from src.download import download_image
from src.ee_init import init_ee
from src.features import FEATURE_SETS, band_names, feature_image
from src.grid import describe, subgrid, target_grid
from src.provenance import write_provenance


def crop_labels(cfg: dict, col_off: int, row_off: int, sub: dict, out_path: str) -> None:
    if os.path.exists(out_path):
        return
    with rasterio.open(cfg["labels"]["path"]) as src:
        win = Window(col_off, row_off, sub["width"], sub["height"])
        data = src.read(1, window=win)
        profile = src.profile | {
            "width": sub["width"], "height": sub["height"],
            "transform": src.window_transform(win), "compress": "deflate",
        }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
    print(f"  [done] {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=list(FEATURE_SETS), default=list(FEATURE_SETS))
    args = ap.parse_args()

    cfg = load_config()
    if not cfg["demo"].get("bbox"):
        sys.exit("demo.bbox is not set in the config")
    init_ee(cfg)
    grid = target_grid(cfg)
    sub, col_off, row_off = subgrid(grid, tuple(cfg["demo"]["bbox"]))
    print(f"Demo tile: {describe(sub)}")
    region = aoi_ee_geometry(cfg)

    if cfg["labels"]["path"] and os.path.exists(cfg["labels"]["path"]):
        crop_labels(cfg, col_off, row_off, sub, data_path(cfg, "demo", run_tag(cfg), "labels.tif"))

    for name in args.sets:
        print(f"\n[{name}]")
        bands = band_names(cfg, name)
        out_path = data_path(cfg, "demo", run_tag(cfg), f"{name}.tif")
        download_image(feature_image(name, cfg, region, sub), bands, sub, out_path,
                       max_mb=cfg["demo"]["tile_max_mb"], max_retries=cfg["demo"]["max_retries"])
        write_provenance(out_path, cfg, sub, feature_set=name, bands=bands,
                         demo_bbox=cfg["demo"]["bbox"])


if __name__ == "__main__":
    main()
