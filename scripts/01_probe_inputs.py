#!/usr/bin/env python
"""Check input availability for the AOI and study year BEFORE sampling.

For each season window and each month it reports, over the AOI:
  * number of S2 and S1 scenes intersecting the AOI
  * mean clear S2 observations / S1 observations per pixel
  * % of pixels with NO clear S2 view / NO S1 scene (these become NaN)
and whether an AlphaEarth embedding exists for the year.

A window where many pixels have no clear S2 view means the season centre or
window length should change (config ``seasons``).

Usage:
    python scripts/01_probe_inputs.py
"""
import _bootstrap  # noqa: F401

import math

import ee

from src.aoi import aoi_ee_geometry
from src.composites import count_obs, s1_collection, s2_collection, window_composite
from src.config import load_config
from src.ee_init import init_ee
from src.features import ALPHAEARTH_ID, month_windows, season_window

MIN_SCALE = 300            # metres; coarse is fine for availability statistics
TARGET_PIXELS = 250_000    # keeps the reduction inside interactive limits for big AOIs


def main() -> None:
    cfg = load_config()
    init_ee(cfg)
    region = aoi_ee_geometry(cfg)
    year = cfg["study_year"]

    windows = [(s, *season_window(cfg, s)) for s in cfg["seasons"]] + month_windows(cfg)

    counts = {}
    stats_bands = []
    for label, start, end in windows:
        counts[label] = ee.Dictionary({
            "s2_scenes": s2_collection(region, start, end, cfg).size(),
            "s1_scenes": s1_collection(region, start, end, cfg).size(),
        })
        s2c = window_composite(region, start, end, cfg).select("s2_count")
        # S1 is probed even when sentinel1.enabled is false, to show availability.
        s1c = count_obs(s1_collection(region, start, end, cfg),
                        cfg["sentinel1"]["polarizations"][0], "s1_count")
        stats_bands += [
            s2c.rename(f"{label}_s2_mean"), s1c.rename(f"{label}_s1_mean"),
            s2c.eq(0).rename(f"{label}_s2_none"), s1c.eq(0).rename(f"{label}_s1_none"),
        ]

    scale = max(MIN_SCALE, math.sqrt(region.area(maxError=100).getInfo() / TARGET_PIXELS))
    print(f"Probe statistics at {scale:.0f} m")
    stats = ee.Image.cat(stats_bands).toFloat().reduceRegion(
        reducer=ee.Reducer.mean(), geometry=region, scale=scale,
        maxPixels=1e10, tileScale=4,
    )
    ae = ee.ImageCollection(ALPHAEARTH_ID).filterDate(
        f"{year}-01-01", f"{year + 1}-01-01").filterBounds(region).size()

    result = ee.Dictionary({"counts": counts, "stats": stats, "ae_tiles": ae}).getInfo()
    c, s = result["counts"], result["stats"]

    print(f"\nInput availability, AOI '{cfg['aoi']['name']}', {year}\n")
    print(f"{'window':<6} {'dates':<23} {'S2 scn':>6} {'S1 scn':>6} "
          f"{'S2 obs/px':>9} {'S1 obs/px':>9} {'%px no S2':>9} {'%px no S1':>9}")
    for label, start, end in windows:
        print(f"{label:<6} {start} - {end} {c[label]['s2_scenes']:>6} {c[label]['s1_scenes']:>6} "
              f"{s[f'{label}_s2_mean']:>9.1f} {s[f'{label}_s1_mean']:>9.1f} "
              f"{100 * s[f'{label}_s2_none']:>9.1f} {100 * s[f'{label}_s1_none']:>9.1f}")
    print(f"\nAlphaEarth tiles for {year}: {result['ae_tiles']}")
    if result["ae_tiles"] == 0:
        print("  [warn] no AlphaEarth embedding for this AOI/year")


if __name__ == "__main__":
    main()
