"""Sample a feature image at the label points, in chunks, via Earth Engine.

Points are sent as exact pixel centres in the grid CRS and sampled with the
grid's projection, so each value comes from the same pixel as its label.

Masked pixels (no clear S2 view in a window, no S1 scene, no AlphaEarth tile)
would make ``sampleRegions`` silently drop the whole point, so the image is
unmasked to ``NODATA`` first and converted back to NaN locally.

Chunks are spatially compact (points are ordered by ``CELL_DEG`` lon/lat cells
before chunking): a chunk of points scattered over the whole AOI touches
hundreds of Sentinel scenes and, with the 10 m -> grid aggregation, exceeds
Earth Engine's per-request memory.

Each chunk is written to its own parquet file, so an interrupted run resumes
where it stopped (existing chunk files are skipped).
"""
from __future__ import annotations

import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import numpy as np
import pandas as pd

from .grid import ee_projection

NODATA = -9999.0
CELL_DEG = 0.5


def spatial_order(points: pd.DataFrame) -> pd.DataFrame:
    """Points ordered by 0.5 deg cell (row-major, serpentine), then point_id."""
    cy = np.floor(points["lat"] / CELL_DEG).astype(int)
    cx = np.floor(points["lon"] / CELL_DEG).astype(int)
    cx = np.where(cy % 2 == 0, cx, -cx)  # serpentine keeps consecutive cells adjacent
    key = pd.DataFrame({"cy": cy, "cx": cx, "pid": points["point_id"]}, index=points.index)
    return points.loc[key.sort_values(["cy", "cx", "pid"]).index]


def _points_fc(chunk: pd.DataFrame, crs: str) -> ee.FeatureCollection:
    feats = [
        ee.Feature(ee.Geometry.Point([float(x), float(y)], crs), {"point_id": int(pid)})
        for pid, x, y in zip(chunk["point_id"], chunk["x"], chunk["y"])
    ]
    return ee.FeatureCollection(feats)


def _footprints_fc(chunk: pd.DataFrame, grid: dict) -> ee.FeatureCollection:
    h = grid["res"] / 2
    feats = [
        ee.Feature(ee.Geometry.Rectangle([float(x) - h, float(y) - h, float(x) + h, float(y) + h],
                                         grid["crs"], False),
                   {"point_id": int(pid)})
        for pid, x, y in zip(chunk["point_id"], chunk["x"], chunk["y"])
    ]
    return ee.FeatureCollection(feats)


def _sample_chunk(image: ee.Image, chunk: pd.DataFrame, grid: dict, bands: list[str],
                  max_retries: int, native_scale: float | None = None) -> pd.DataFrame:
    if native_scale:
        # Area-weighted mean of the native pixels inside each label pixel's footprint.
        # Only those few pixels are computed, unlike reduceResolution, which builds
        # whole tiles and runs out of memory on the monthly stack.
        samples = image.select(bands).reduceRegions(
            collection=_footprints_fc(chunk, grid), reducer=ee.Reducer.mean(),
            scale=native_scale, crs=grid["crs"],
        ).map(lambda f: f.setGeometry(None))
    else:
        samples = image.unmask(NODATA).sampleRegions(
            collection=_points_fc(chunk, grid["crs"]), properties=["point_id"],
            projection=ee_projection(grid), geometries=False,
        )
    last_err = None
    for attempt in range(max_retries):
        try:
            feats = samples.getInfo()["features"]
            break
        except Exception as err:  # noqa: BLE001 - retry any EE/network failure
            last_err = err
            wait = 2 ** attempt
            print(f"      retry {attempt + 1}/{max_retries}: {err} (wait {wait}s)")
            time.sleep(wait)
    else:
        raise RuntimeError(f"chunk failed after {max_retries} attempts: {last_err}")

    df = pd.DataFrame([f["properties"] for f in feats])
    missing = set(chunk["point_id"]) - set(df.get("point_id", []))
    if missing:
        raise RuntimeError(f"{len(missing)} points missing from EE result (e.g. {sorted(missing)[:5]})")
    df = df.reindex(columns=["point_id"] + bands)  # fully masked footprints have no value
    vals = df[bands].astype("float32")
    df[bands] = vals.where(vals != NODATA, np.nan)
    return df


def sample_feature_set(image: ee.Image, points: pd.DataFrame, grid: dict, bands: list[str],
                       out_path: str, chunk_size: int, workers: int = 4,
                       max_retries: int = 5, native_scale: float | None = None) -> pd.DataFrame:
    """Sample ``image`` at all ``points``; write ``out_path`` (parquet) and return it.

    With ``native_scale`` (metres), each value is the mean of the image's pixels
    at that scale inside the label pixel; otherwise the value at the pixel centre.
    """
    chunk_dir = out_path.replace(".parquet", "_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    points = spatial_order(points)
    chunks = [points.iloc[i:i + chunk_size] for i in range(0, len(points), chunk_size)]
    todo = []
    for i, chunk in enumerate(chunks):
        path = os.path.join(chunk_dir, f"chunk_{i:05d}.parquet")
        if not os.path.exists(path):
            todo.append((i, chunk, path))
    print(f"    {len(chunks)} chunks of <= {chunk_size} points; {len(todo)} to fetch")

    def work(item):
        i, chunk, path = item
        t0 = time.time()
        df = _sample_chunk(image, chunk, grid, bands, max_retries, native_scale)
        df.to_parquet(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        return i, time.time() - t0

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, item) for item in todo]
        for fut in as_completed(futures):
            i, secs = fut.result()
            done += 1
            print(f"    chunk {i:05d} done in {secs:.0f}s ({done}/{len(todo)})")

    parts = sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.parquet")))
    out = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    out = out.sort_values("point_id").reset_index(drop=True)
    if len(out) != len(points):
        raise RuntimeError(f"expected {len(points)} rows, got {len(out)} "
                           f"(stale chunks in {chunk_dir}? delete it and rerun)")
    out.to_parquet(out_path, index=False)
    return out
