#!/usr/bin/env python
"""QA report for the sample tables (and demo tile, if downloaded).

Checks:
  * points per sample/class, number of spatial blocks
  * NaN rate per window (wet/dry, m01..m12) and for AlphaEarth
  * value ranges: S2 reflectance (expect ~0-1), S1 dB (expect ~ -30..+5),
    AlphaEarth vector norms (expect ~1)
  * sanity baseline: dry-season MNDWI = (B3 - B11) / (B3 + B11) by class.
    Year-round water should be clearly positive and no-water clearly negative;
    if not, something upstream is wrong.
  * thumbnails of the demo tile (dry-season true colour + labels)

Output: data/qa/<aoi>_<year>/qa_report.md (+ PNGs). Also printed.

Usage:
    python scripts/05_qa.py
"""
import _bootstrap  # noqa: F401

import os
import sys

import numpy as np
import pandas as pd

from src.config import data_path, load_config, run_tag
from src.features import month_windows


def section(lines, title):
    lines += ["", f"## {title}", ""]


def window_nan_table(df: pd.DataFrame, prefixes: list[str], s2b: str, s1b: str) -> pd.DataFrame:
    rows = []
    for p in prefixes:
        row = {
            "window": p,
            "% NaN S2": 100 * df[f"{p}_{s2b}"].isna().mean(),
            "median S2 obs": df[f"{p}_s2_count"].median(),
        }
        if f"{p}_{s1b}" in df:
            row["% NaN S1"] = 100 * df[f"{p}_{s1b}"].isna().mean()
            row["median S1 obs"] = df[f"{p}_s1_count"].median()
        rows.append(row)
    return pd.DataFrame(rows).round(1)


def value_ranges(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    vals = df[cols].to_numpy().ravel()
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return pd.DataFrame()
    q = np.percentile(vals, [0, 1, 50, 99, 100])
    return pd.DataFrame([q], columns=["min", "p1", "median", "p99", "max"]).round(3)


def thumbnails(cfg, demo_dir, qa_dir, lines):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio

    td = os.path.join(demo_dir, "twodate.tif")
    lb = os.path.join(demo_dir, "labels.tif")
    if not (os.path.exists(td) or os.path.exists(lb)):
        return
    section(lines, "Demo tile thumbnails")
    if os.path.exists(td):
        with rasterio.open(td) as src:
            names = list(src.descriptions)
            rgb = np.stack([src.read(names.index(f"dry_{b}") + 1) for b in ("B4", "B3", "B2")], -1)
        rgb = np.where(rgb == -9999, np.nan, rgb)
        rgb = np.clip(rgb / np.nanpercentile(rgb, 98), 0, 1)
        plt.imsave(os.path.join(qa_dir, "demo_dry_truecolour.png"), np.nan_to_num(rgb))
        lines.append("![dry true colour](demo_dry_truecolour.png)")
    if os.path.exists(lb):
        with rasterio.open(lb) as src:
            lab = src.read(1).astype(float)
            lab[lab == src.nodata] = np.nan
        plt.imsave(os.path.join(qa_dir, "demo_labels.png"), lab, cmap="viridis", vmin=0, vmax=2)
        lines.append("![labels (0 no water, 1 ephemeral, 2 year-round)](demo_labels.png)")


def main() -> None:
    cfg = load_config()
    tag = run_tag(cfg)
    sdir = os.path.dirname(data_path(cfg, "samples", tag, "x"))
    qa_dir = os.path.dirname(data_path(cfg, "qa", tag, "x"))
    pts_path = os.path.join(sdir, "points.parquet")
    if not os.path.exists(pts_path):
        sys.exit(f"{pts_path} not found; run scripts/02_make_points.py first")

    names = {v: k for k, v in cfg["labels"]["classes"].items()}
    pts = pd.read_parquet(pts_path)
    pts["class"] = pts["label"].map(names)
    s2b, s1b = cfg["sentinel2"]["bands"][0], cfg["sentinel1"]["polarizations"][0]

    lines = [f"# QA report: {tag}"]
    section(lines, "Points")
    lines.append(pts.groupby(["sample", "class"]).size().rename("n").reset_index().to_markdown(index=False))
    lines.append(f"\nSpatial blocks: {pts['block_id'].nunique()}")

    path = os.path.join(sdir, "twodate.parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path).merge(pts[["point_id", "class"]], on="point_id")
        section(lines, "Two-date set")
        lines.append(window_nan_table(df, list(cfg["seasons"]), s2b, s1b).to_markdown(index=False))
        s2cols = [f"{p}_{b}" for p in cfg["seasons"] for b in cfg["sentinel2"]["bands"]]
        s1cols = [f"{p}_{b}" for p in cfg["seasons"] for b in cfg["sentinel1"]["polarizations"]]
        s1cols = [c for c in s1cols if c in df]
        lines += ["", "S2 reflectance:", value_ranges(df, s2cols).to_markdown(index=False)]
        if s1cols:
            lines += ["", "S1 dB:", value_ranges(df, s1cols).to_markdown(index=False)]
        if "dry_B3" in df and "dry_B11" in df:
            df["dry_mndwi"] = (df["dry_B3"] - df["dry_B11"]) / (df["dry_B3"] + df["dry_B11"])
            section(lines, "Sanity baseline: dry-season MNDWI by class")
            lines.append(df.groupby("class")["dry_mndwi"].describe().round(3).to_markdown())

    path = os.path.join(sdir, "monthly.parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path)
        section(lines, "Monthly set")
        lines.append(window_nan_table(df, [m for m, _, _ in month_windows(cfg)], s2b, s1b)
                     .to_markdown(index=False))

    path = os.path.join(sdir, "alphaearth.parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path)
        cols = [c for c in df if c.startswith("A")]
        norms = np.linalg.norm(df[cols].to_numpy(), axis=1)
        section(lines, "AlphaEarth")
        lines.append(f"% rows with NaN: {100 * df[cols].isna().any(axis=1).mean():.1f}")
        lines.append(f"\nVector norm: median {np.nanmedian(norms):.3f}, "
                     f"p1 {np.nanpercentile(norms, 1):.3f}, p99 {np.nanpercentile(norms, 99):.3f}")

    thumbnails(cfg, os.path.dirname(data_path(cfg, "demo", tag, "x")), qa_dir, lines)

    report = "\n".join(lines) + "\n"
    out = os.path.join(qa_dir, "qa_report.md")
    with open(out, "w") as fh:
        fh.write(report)
    print(report)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
