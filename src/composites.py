"""Sentinel-2 + Sentinel-1 composites for one date window.

Sentinel-2 (``COPERNICUS/S2_SR_HARMONIZED``)
  * Cloud Score+ (``GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED``) ``cs_cdf`` mask.
  * Only the HARMONIZED collection: it removes the +1000 DN offset that
    Processing Baseline 04.00 added from 25 Jan 2022, so all of 2022 is consistent.
  * Each scene is set to bilinear resampling BEFORE compositing, so the 20 m bands
    are interpolated from their native grid when reprojected to 10 m. (Calling
    ``resample`` on the composite instead would interpolate in the composite's
    default 1-degree projection — the bug the reference repo documents.)
  * Median (or mean) of clear pixels, scaled to 0-1 reflectance.

Sentinel-1 (``COPERNICUS/S1_GRD``)
  * IW mode, scenes carrying both VV and VH, optional orbit-pass filter.
  * Values are dB. Earth Engine's preprocessing already removes border noise.
    ``border_noise_db`` (default off) adds a dB floor mask; avoid it, because calm
    open water is often darker than -30 dB VH and would be masked.
  * Mean is taken in LINEAR power and converted back to dB (a dB mean is biased).
  * ``sentinel1.enabled: false`` drops S1 entirely. Earth Engine has NO S1 scenes
    over KAZA in 2022 (and almost none in 2023-2024): after S1B failed in Dec 2021,
    S1A stopped imaging southern Africa until S1C (2025).

Output bands: the S2 bands, ``s2_count``, and if S1 is enabled ``VV``, ``VH``,
``s1_count``. Counts are clear observations per pixel in the window (0 if none).
"""
from __future__ import annotations

import ee

S2_ID = "COPERNICUS/S2_SR_HARMONIZED"
CS_PLUS_ID = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
S1_ID = "COPERNICUS/S1_GRD"


def s2_collection(region: ee.Geometry, start: str, end: str, cfg: dict) -> ee.ImageCollection:
    """Cloud-masked, bilinear-resampled S2 scenes (raw DN) for the window."""
    c = cfg["sentinel2"]
    threshold = c["cloud_score_threshold"]
    cs_plus = ee.ImageCollection(CS_PLUS_ID)

    def prep(img):
        clear = img.linkCollection(cs_plus, ["cs_cdf"]).select("cs_cdf").gte(threshold)
        return img.select(c["bands"]).updateMask(clear).resample("bilinear")

    return (
        ee.ImageCollection(S2_ID)
        .filterBounds(region)
        .filterDate(start, end)
        .map(prep)
    )


def s1_collection(region: ee.Geometry, start: str, end: str, cfg: dict) -> ee.ImageCollection:
    """S1 IW scenes (dB) with border noise masked, for the window."""
    c = cfg["sentinel1"]
    pols = c["polarizations"]
    col = (
        ee.ImageCollection(S1_ID)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
    )
    for p in pols:
        col = col.filter(ee.Filter.listContains("transmitterReceiverPolarisation", p))
    if c.get("orbit_pass"):
        col = col.filter(ee.Filter.eq("orbitProperties_pass", c["orbit_pass"]))

    floor = c.get("border_noise_db")

    def prep(img):
        img = img.select(pols)
        if floor is None:
            return img
        return img.updateMask(img.gt(floor).reduce(ee.Reducer.min()))

    return col.map(prep)


def _or_masked(col: ee.ImageCollection, img: ee.Image, bands: list[str]) -> ee.Image:
    """``img`` if ``col`` has scenes, else fully masked ``bands`` (so the band list is fixed)."""
    empty = ee.Image.constant([0] * len(bands)).rename(bands).toFloat().updateMask(0)
    return ee.Image(ee.Algorithms.If(col.size().gt(0), img, empty)).select(bands)


def count_obs(col: ee.ImageCollection, band: str, name: str) -> ee.Image:
    """Per-pixel count of unmasked observations of ``band`` (0 if none)."""
    counted = _or_masked(col, col.select(band).count().rename(name), [name])
    return counted.unmask(0).toInt16()


def window_composite(region: ee.Geometry, start: str, end: str, cfg: dict) -> ee.Image:
    """S2 + S1 composite for ``[start, end)`` with per-pixel observation counts."""
    s2_bands = cfg["sentinel2"]["bands"]
    pols = cfg["sentinel1"]["polarizations"]

    s2 = s2_collection(region, start, end, cfg)
    reducer = cfg["sentinel2"].get("reducer", "median")
    if reducer not in ("median", "mean"):
        raise ValueError(f"Unknown sentinel2.reducer '{reducer}'")
    s2_img = s2.median() if reducer == "median" else s2.mean()
    s2_img = _or_masked(s2, s2_img, s2_bands).divide(10000).toFloat()

    s2_count = count_obs(s2, s2_bands[0], "s2_count")
    if not s1_enabled(cfg):
        return ee.Image.cat([s2_img, s2_count])

    s1 = s1_collection(region, start, end, cfg)
    s1_lin = s1.map(lambda img: ee.Image(10).pow(img.divide(10)))
    s1_db = s1_lin.mean().log10().multiply(10)
    s1_img = _or_masked(s1, s1_db, pols).toFloat()
    return ee.Image.cat([s2_img, s1_img, s2_count, count_obs(s1, pols[0], "s1_count")])


def s1_enabled(cfg: dict) -> bool:
    return cfg["sentinel1"].get("enabled", True)


def composite_band_names(cfg: dict) -> list[str]:
    s2 = cfg["sentinel2"]["bands"]
    if not s1_enabled(cfg):
        return s2 + ["s2_count"]
    return s2 + cfg["sentinel1"]["polarizations"] + ["s2_count", "s1_count"]
