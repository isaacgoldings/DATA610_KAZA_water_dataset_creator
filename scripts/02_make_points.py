#!/usr/bin/env python
"""Draw stratified sample points from the label raster (local, no Earth Engine).

Output: data/samples/<aoi>_<year>/points.parquet (+ .json provenance)
Columns: point_id, sample (balanced | proportional), row, col, label,
         label_reclass (the template's long-term class, if labels.template is set),
         x, y (pixel centre, grid CRS), lon, lat, block_id

Usage:
    python scripts/02_make_points.py
"""
import _bootstrap  # noqa: F401

import os
import sys

from src.config import data_path, load_config, run_tag
from src.grid import describe, target_grid
from src.labels import make_points
from src.provenance import write_provenance


def main() -> None:
    cfg = load_config()
    label_path = cfg["labels"]["path"]
    if not label_path or not os.path.exists(label_path):
        sys.exit(f"Label raster not found: {label_path}\n"
                 "Set labels.path, or run scripts/00_make_jrc_labels.py to build it.")

    grid = target_grid(cfg)
    print(f"Grid (from label raster): {describe(grid)}")
    pts = make_points(cfg, grid)

    out_path = data_path(cfg, "samples", run_tag(cfg), "points.parquet")
    pts.to_parquet(out_path, index=False)
    write_provenance(out_path, cfg, grid, n_points=len(pts))

    names = {v: k for k, v in cfg["labels"]["classes"].items()}
    print("\nPoints per sample and class:")
    print(pts.assign(cls=pts["label"].map(names)).groupby(["sample", "cls"]).size().to_string())
    print(f"\nSpatial blocks: {pts['block_id'].nunique()} "
          f"({cfg['sampling']['block_size_km']} km)")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
