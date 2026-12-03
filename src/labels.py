"""Label raster handling and local stratified point sampling.

The label raster (JRC yearly classes, from scripts/00_make_jrc_labels.py) stays local. Points
are drawn here, on its pixel centres, and only the points go to Earth Engine.

Two samples are drawn:
  * ``balanced``     - ``points_per_class`` pixels from each class (for training
                       with equal class weight)
  * ``proportional`` - ``proportional_points`` pixels uniformly over all valid
                       pixels (natural class frequencies, for honest accuracy)

Each point carries a ``block_id`` (``block_size_km`` cell in a metric CRS, see
``grid.metric_crs``)
so train/test splits can be made by spatial block.

The KAZA AOI label raster is ~1.5 billion pixels, too big to hold in memory, so the
raster is read in horizontal strips, twice:
  1. count pixels of each class per strip;
  2. split each class's quota across strips in proportion to those counts
     (multinomial draw) and sample that many pixels inside each strip.
This gives a uniform random sample per class without loading the whole raster.
Pixels outside the AOI polygon, and codes not listed in ``labels.classes``, are
treated as nodata.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import Window
from shapely.ops import transform as shp_transform

from .aoi import aoi_shape
from .grid import metric_crs

STRIP_ROWS = 512


def _aoi_in_grid_crs(cfg: dict, grid: dict):
    to_grid = Transformer.from_crs("EPSG:4326", grid["crs"], always_xy=True).transform
    return shp_transform(to_grid, aoi_shape(cfg))


def _strips(cfg: dict, grid: dict, halo: int = 0):
    """Yield ``(row0, n_rows, strip)``; ``strip`` has ``halo`` extra rows each side.

    Pixels outside the AOI or with unknown codes are set to nodata.
    """
    nodata = cfg["labels"]["nodata"]
    codes = np.array(sorted(cfg["labels"]["classes"].values()))
    shape = _aoi_in_grid_crs(cfg, grid)
    with rasterio.open(cfg["labels"]["path"]) as src:
        for row0 in range(0, src.height, STRIP_ROWS):
            n = min(STRIP_ROWS, src.height - row0)
            top = max(0, row0 - halo)
            bottom = min(src.height, row0 + n + halo)
            win = Window(0, top, src.width, bottom - top)
            strip = src.read(1, window=win)
            bad = ~np.isin(strip, codes)
            outside = geometry_mask([shape], out_shape=strip.shape,
                                    transform=src.window_transform(win))
            strip = np.where(bad | outside, nodata, strip).astype(np.int32)
            yield row0, n, row0 - top, strip


def _interior(strip: np.ndarray, rows: np.ndarray, cols: np.ndarray, cls: int, k: int) -> np.ndarray:
    """True where the (2k+1)^2 window around each (row, col) of ``strip`` is all ``cls``."""
    h, w = strip.shape
    ok = np.ones(rows.shape, dtype=bool)
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            ok &= strip[np.clip(rows + dr, 0, h - 1), np.clip(cols + dc, 0, w - 1)] == cls
    return ok


def _read_at(path: str, rows: pd.Series, cols: pd.Series) -> np.ndarray:
    """Raster values at (row, col), reading one strip at a time."""
    out = np.empty(len(rows), dtype=np.int32)
    with rasterio.open(path) as src:
        for row0 in range(0, src.height, STRIP_ROWS):
            sel = ((rows >= row0) & (rows < row0 + STRIP_ROWS)).to_numpy()
            if sel.any():
                n = min(STRIP_ROWS, src.height - row0)
                strip = src.read(1, window=Window(0, row0, src.width, n))
                out[sel] = strip[rows[sel] - row0, cols[sel]]
    return out


def make_points(cfg: dict, grid: dict) -> pd.DataFrame:
    """Draw the balanced + proportional point samples from the label raster."""
    s = cfg["sampling"]
    nodata = cfg["labels"]["nodata"]
    classes = cfg["labels"]["classes"]
    k = cfg["labels"].get("erode_boundaries_px", 0)
    rng = np.random.default_rng(s["seed"])

    # "groups" to sample: each class (balanced) and all valid pixels (proportional)
    groups = [(f"balanced/{name}", code, s["points_per_class"]) for name, code in classes.items()]
    groups.append(("proportional", None, s["proportional_points"]))

    def members(strip, code):
        return strip != nodata if code is None else strip == code

    # Pass 1: per-strip counts for every group.
    counts = []
    for _, n, off, strip in _strips(cfg, grid):
        core = strip[off:off + n]
        counts.append([int(members(core, code).sum()) for _, code, _ in groups])
    counts = np.array(counts)  # (n_strips, n_groups)
    totals = counts.sum(axis=0)
    print(f"  {len(counts)} strips of {STRIP_ROWS} rows; "
          f"valid label pixels in AOI: {int(totals[-1]):,}")

    # Split each group's quota across strips in proportion to its counts.
    quotas = np.zeros_like(counts)
    for g, (_, _, n_target) in enumerate(groups):
        if totals[g] > 0:
            n_g = min(n_target, int(totals[g]))
            quotas[:, g] = rng.multinomial(n_g, counts[:, g] / totals[g])

    # Pass 2: sample inside each strip.
    rows_out, cols_out, sample_out = [], [], []
    for si, (row0, n, off, strip) in enumerate(_strips(cfg, grid, halo=k)):
        core = strip[off:off + n]
        for g, (gname, code, _) in enumerate(groups):
            q = quotas[si, g]
            if q == 0:
                continue
            erode = k > 0 and code is not None
            idx = np.flatnonzero(members(core, code))
            # When eroding, draw extra candidates since some will be edge pixels.
            n_draw = min(idx.size, 3 * q + 10) if erode else q
            take = idx if idx.size <= n_draw else rng.choice(idx, size=n_draw, replace=False)
            r, c = np.divmod(take, core.shape[1])
            if erode:
                keep = np.flatnonzero(_interior(strip, r + off, c, code, k))[:q]
                r, c = r[keep], c[keep]
            rows_out.append(r + row0)
            cols_out.append(c)
            sample_out.append(np.full(r.size, gname.split("/")[0], dtype=object))

    pts = pd.DataFrame({
        "sample": np.concatenate(sample_out),
        "row": np.concatenate(rows_out).astype(np.int64),
        "col": np.concatenate(cols_out).astype(np.int64),
    })

    pts["label"] = _read_at(cfg["labels"]["path"], pts["row"], pts["col"]).astype(np.int16)
    template = cfg["labels"].get("template")
    if template:
        pts["label_reclass"] = _read_at(template, pts["row"], pts["col"]).astype(np.int16)

    names = {v: k_ for k_, v in classes.items()}
    for g, (gname, code, n_target) in enumerate(groups):
        got = (pts["sample"] == "proportional").sum() if code is None else \
              ((pts["sample"] == "balanced") & (pts["label"] == code)).sum()
        label = gname if code is None else f"balanced {names[code]} (code {code})"
        print(f"  {label:<32} {int(totals[g]):>14,} px available, {got:,} sampled")
        if got < n_target:
            print(f"  [warn] fewer points than requested for {label}")

    a, _, c0, _, e, f0 = grid["transform"]
    pts["x"] = c0 + (pts["col"] + 0.5) * a
    pts["y"] = f0 + (pts["row"] + 0.5) * e
    to_ll = Transformer.from_crs(grid["crs"], "EPSG:4326", always_xy=True)
    pts["lon"], pts["lat"] = to_ll.transform(pts["x"].to_numpy(), pts["y"].to_numpy())

    # Blocks are square in metres, even on a geographic (lon/lat) grid.
    mx, my = Transformer.from_crs("EPSG:4326", metric_crs(grid), always_xy=True).transform(
        pts["lon"].to_numpy(), pts["lat"].to_numpy())
    bs = s["block_size_km"] * 1000
    pts["block_id"] = (
        (mx // bs).astype(np.int64).astype(str) + "_"
        + (my // bs).astype(np.int64).astype(str)
    )
    # Shuffle so Earth Engine chunks mix classes and places, then number.
    pts = pts.sample(frac=1, random_state=s["seed"]).reset_index(drop=True)
    pts.insert(0, "point_id", np.arange(len(pts), dtype=np.int64))
    cols = ["point_id", "sample", "row", "col", "label", "label_reclass",
            "x", "y", "lon", "lat", "block_id"]
    return pts[[c for c in cols if c in pts.columns]]
