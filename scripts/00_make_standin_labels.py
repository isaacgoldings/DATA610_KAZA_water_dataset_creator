#!/usr/bin/env python
"""Make a STAND-IN label raster from JRC Global Surface Water (TESTING ONLY).

The team's 10 m 2022 water maps are the real ground truth. Until they arrive,
this writes JRC ``YearlyHistory`` for 2021 (the last year JRC covers) onto the
AOI grid at 10 m, recoded to the project's classes:

    JRC 1 not water -> 0 no_water
    JRC 2 seasonal  -> 1 ephemeral
    JRC 3 permanent -> 2 year_round
    JRC 0 no data   -> nodata (255)
    masked          -> 0 no_water  (YearlyHistory is masked outside the area that
                                    was ever water, i.e. those pixels are dry land)

It is a different year and native 30 m, so never report results from it.

Output: the path in ``labels.path`` (default data/labels/jrc_standin_2021.tif)

Usage:
    python scripts/00_make_standin_labels.py
"""
import _bootstrap  # noqa: F401

import ee

from src.config import load_config
from src.download import download_image
from src.ee_init import init_ee
from src.grid import describe, grid_from_aoi

JRC_YEARLY = "JRC/GSW1_4/YearlyHistory"
JRC_YEAR = 2021


def main() -> None:
    cfg = load_config()
    init_ee(cfg)
    out_path = cfg["labels"]["path"]
    grid = grid_from_aoi(cfg)  # the stand-in defines the grid; never read it back here
    print(f"Stand-in label grid: {describe(grid)}")

    c = cfg["labels"]["classes"]
    jrc = (
        ee.ImageCollection(JRC_YEARLY)
        .filter(ee.Filter.eq("year", JRC_YEAR))
        .first()
        .select("waterClass")
    )
    nodata = cfg["labels"]["nodata"]
    label = (
        jrc.remap([0, 1, 2, 3], [nodata, c["no_water"], c["ephemeral"], c["year_round"]])
        .unmask(c["no_water"])
        .rename("label")
    )
    download_image(label, ["label"], grid, out_path, dtype="uint8", nodata=nodata)
    print("\nSTAND-IN labels written. Replace labels.path with the team's maps for real results.")


if __name__ == "__main__":
    main()
