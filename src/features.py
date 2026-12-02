"""The three input sets, each as one ``ee.Image``.

* ``twodate``    - S2 + S1 composite for a wet-season and a dry-season window.
                   Bands ``wet_B2 ... wet_B12, [wet_VV, wet_VH,] wet_s2_count,
                   [wet_s1_count,] dry_...`` -> 20 features + 2 counts (S2 only),
                   or 24 + 4 with S1.
* ``monthly``    - the same composite for each calendar month of the study year
                   (the custom encoder's input). Bands ``m01_B2 ... m12_s2_count``
                   -> 120 features + 12 counts (S2 only), or 144 + 24 with S1.
* ``alphaearth`` - Google AlphaEarth annual embedding for the study year
                   (``GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL``), bands ``A00 ... A63``.

Images are masked where there is no data; the sampling and
download code decides how to encode missing values.
"""
from __future__ import annotations

from datetime import date, timedelta

import ee

from .composites import composite_band_names, window_composite

ALPHAEARTH_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
ALPHAEARTH_BANDS = [f"A{i:02d}" for i in range(64)]


def season_window(cfg: dict, season: str) -> tuple[str, str]:
    """``[start, end)`` ISO dates of a season's window (centre +/- window_days/2)."""
    s = cfg["seasons"][season]
    month, day = (int(x) for x in s["center"].split("-"))
    center = date(cfg["study_year"], month, day)
    half = timedelta(days=s["window_days"] / 2)
    return (center - half).isoformat(), (center + half).isoformat()


def month_windows(cfg: dict) -> list[tuple[str, str, str]]:
    """``(label, start, end)`` for each calendar month of the study year."""
    y = cfg["study_year"]
    out = []
    for m in range(1, 13):
        end = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
        out.append((f"m{m:02d}", date(y, m, 1).isoformat(), end.isoformat()))
    return out


def _prefixed(img: ee.Image, prefix: str, names: list[str]) -> ee.Image:
    return img.select(names, [f"{prefix}_{n}" for n in names])


def twodate_image(cfg: dict, region: ee.Geometry) -> ee.Image:
    names = composite_band_names(cfg)
    parts = []
    for season in cfg["seasons"]:
        start, end = season_window(cfg, season)
        parts.append(_prefixed(window_composite(region, start, end, cfg), season, names))
    return ee.Image.cat(parts)


def monthly_image(cfg: dict, region: ee.Geometry) -> ee.Image:
    names = composite_band_names(cfg)
    parts = [
        _prefixed(window_composite(region, start, end, cfg), label, names)
        for label, start, end in month_windows(cfg)
    ]
    return ee.Image.cat(parts)


def alphaearth_image(cfg: dict, region: ee.Geometry) -> ee.Image:
    y = cfg["study_year"]
    return (
        ee.ImageCollection(ALPHAEARTH_ID)
        .filterDate(f"{y}-01-01", f"{y + 1}-01-01")
        .filterBounds(region)
        .mosaic()
        .select(ALPHAEARTH_BANDS)
        .toFloat()
    )


def band_names(cfg: dict, feature_set: str) -> list[str]:
    names = composite_band_names(cfg)
    if feature_set == "twodate":
        return [f"{s}_{n}" for s in cfg["seasons"] for n in names]
    if feature_set == "monthly":
        return [f"{label}_{n}" for label, _, _ in month_windows(cfg) for n in names]
    if feature_set == "alphaearth":
        return list(ALPHAEARTH_BANDS)
    raise KeyError(feature_set)


FEATURE_SETS = {
    "twodate": twodate_image,
    "monthly": monthly_image,
    "alphaearth": alphaearth_image,
}
