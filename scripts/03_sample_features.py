#!/usr/bin/env python
"""Sample the three input sets at the label points via Earth Engine.

Output, one parquet per input set, joined to points.parquet on ``point_id``:
    data/samples/<aoi>_<year>/twodate.parquet      24 features + 4 counts
    data/samples/<aoi>_<year>/monthly.parquet     144 features + 24 counts
    data/samples/<aoi>_<year>/alphaearth.parquet   64 features
Each value is the mean of the 10 m pixels inside the ~27 m label pixel
(AlphaEarth is then rescaled to unit length). Missing values (no clear view /
no scene) are NaN. Interrupted runs resume.

Usage:
    python scripts/03_sample_features.py                   # all three sets
    python scripts/03_sample_features.py --sets twodate alphaearth
"""
import _bootstrap  # noqa: F401

import argparse
import os
import sys

import numpy as np
import pandas as pd

from src.aoi import aoi_ee_geometry
from src.config import data_path, load_config, run_tag
from src.ee_init import init_ee
from src.features import FEATURE_SETS, NATIVE_SCALE_M, band_names
from src.grid import nominal_res_m
from src.grid import target_grid
from src.provenance import write_provenance
from src.sampling import sample_feature_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=list(FEATURE_SETS), default=list(FEATURE_SETS))
    ap.add_argument("--limit", type=int, default=None,
                    help="only sample the first N points (quick test; writes *_testN files)")
    args = ap.parse_args()

    cfg = load_config()
    points_path = data_path(cfg, "samples", run_tag(cfg), "points.parquet")
    if not os.path.exists(points_path):
        sys.exit(f"{points_path} not found; run scripts/02_make_points.py first")
    points = pd.read_parquet(points_path)
    suffix = ""
    if args.limit:
        points = points.sample(n=min(args.limit, len(points)), random_state=0)
        suffix = f"_test{args.limit}"

    init_ee(cfg)
    grid = target_grid(cfg)
    region = aoi_ee_geometry(cfg)
    s = cfg["sampling"]
    # Average the 10 m sensor pixels inside each label pixel when the grid is coarser.
    native = NATIVE_SCALE_M if nominal_res_m(grid) >= 1.5 * NATIVE_SCALE_M else None

    for name in args.sets:
        print(f"\n[{name}] sampling {len(points):,} points")
        image = FEATURE_SETS[name](cfg, region)
        bands = band_names(cfg, name)
        out_path = data_path(cfg, "samples", run_tag(cfg), f"{name}{suffix}.parquet")
        df = sample_feature_set(image, points, grid, bands, out_path,
                                chunk_size=s["chunk_size"], workers=s.get("workers", 4),
                                native_scale=native)
        if name == "alphaearth" and native:
            # Averaging unit vectors shortens them; rescale to length 1 like the source.
            v = df[bands].to_numpy()
            df[bands] = v / np.linalg.norm(v, axis=1, keepdims=True)
            df.to_parquet(out_path, index=False)
        write_provenance(out_path, cfg, grid, feature_set=name, bands=bands, n_points=len(df))
        nan_pct = 100 * df[bands].isna().to_numpy().mean()
        print(f"  wrote {out_path}  ({len(df):,} rows, {len(bands)} columns, {nan_pct:.1f}% NaN)")


if __name__ == "__main__":
    main()
