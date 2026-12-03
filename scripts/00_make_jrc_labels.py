#!/usr/bin/env python
"""Build the label raster: JRC Global Surface Water yearly classes for the study year.

Ground truth is JRC ``YearlyHistory`` (GSW1_4) for ``labels.jrc_year`` (default the
study year; JRC covers 1984-2021), written onto the grid of ``labels.template``
(the team's ``KAZA_water_reclass.tif``, which is on JRC's native 0.00025 deg grid,
so nothing is resampled) and recoded to the project's classes:

    JRC 1 not water -> 0 no_water
    JRC 2 seasonal  -> 1 ephemeral
    JRC 3 permanent -> 2 year_round
    JRC 0 no data   -> nodata (255)   (no usable observation that year)
    masked          -> 0 no_water     (YearlyHistory is masked where it was never water)

Pixels that are nodata in the template (outside the team AOI) are set to nodata.

Output: the path in ``labels.path`` (data/labels/jrc_yearly_<year>.tif). Idempotent.

Usage:
    python scripts/00_make_jrc_labels.py
"""
import _bootstrap  # noqa: F401

import os
import sys

import ee
import numpy as np
import rasterio
from rasterio.windows import Window

from src.config import load_config
from src.download import download_image
from src.ee_init import init_ee
from src.grid import describe, grid_from_raster
from src.provenance import write_provenance

JRC_YEARLY = "JRC/GSW1_4/YearlyHistory"
STRIP_ROWS = 1024


def jrc_label_image(cfg: dict, year: int) -> ee.Image:
    c = cfg["labels"]["classes"]
    nodata = cfg["labels"]["nodata"]
    jrc = (ee.ImageCollection(JRC_YEARLY).filter(ee.Filter.eq("year", year))
           .first().select("waterClass"))
    return (jrc.remap([0, 1, 2, 3], [nodata, c["no_water"], c["ephemeral"], c["year_round"]])
            .unmask(c["no_water"]).rename("label"))


def mask_to_template(raw_path: str, template: str, out_path: str, nodata: int) -> None:
    """Copy ``raw_path`` to ``out_path`` with template-nodata pixels set to nodata."""
    with rasterio.open(raw_path) as raw, rasterio.open(template) as tpl:
        profile = raw.profile | {"compress": "deflate", "predictor": 2, "tiled": True,
                                 "blockxsize": 512, "blockysize": 512}
        with rasterio.open(out_path + ".tmp", "w", **profile) as dst:
            for r0 in range(0, raw.height, STRIP_ROWS):
                win = Window(0, r0, raw.width, min(STRIP_ROWS, raw.height - r0))
                a = raw.read(1, window=win)
                a[tpl.read(1, window=win) == tpl.nodata] = nodata
                dst.write(a, 1, window=win)
            dst.set_band_description(1, "label")
    os.replace(out_path + ".tmp", out_path)


def main() -> None:
    cfg = load_config()
    lab = cfg["labels"]
    out_path, template = lab["path"], lab.get("template")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} already exists; delete it to rebuild")
    if not template or not os.path.exists(template):
        sys.exit(f"labels.template not found: {template}")
    year = lab.get("jrc_year") or cfg["study_year"]
    if year > 2021:
        sys.exit(f"JRC YearlyHistory (GSW1_4) ends in 2021; got {year}")

    init_ee(cfg)
    grid = grid_from_raster(template)
    print(f"JRC {year} labels on the template grid: {describe(grid)}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    raw = out_path.replace(".tif", "_unmasked.tif")
    download_image(jrc_label_image(cfg, year), ["label"], grid, raw,
                   max_mb=cfg["demo"]["tile_max_mb"], max_retries=cfg["demo"]["max_retries"],
                   dtype="uint8", nodata=lab["nodata"])
    print("Masking to the template's valid area")
    mask_to_template(raw, template, out_path, lab["nodata"])
    os.remove(raw)
    write_provenance(out_path, cfg, grid, jrc_collection=JRC_YEARLY, jrc_year=year,
                     template=template)
    with rasterio.open(out_path) as src:
        print(f"[done] {out_path} ({src.width} x {src.height})")


if __name__ == "__main__":
    main()
