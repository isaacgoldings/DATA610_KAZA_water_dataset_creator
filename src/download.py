"""Tiled download of an Earth Engine image onto a grid, written to one GeoTIFF.

Each tile is requested with an explicit ``crs`` + ``crs_transform`` +
``dimensions``, so Earth Engine reprojects server-side onto the exact grid.
``getDownloadURL`` rejects large requests, so the tile size is derived from the
band count (a 168-band stack needs much smaller tiles than a 1-band layer).
Tiles are written straight into their window of the output file.

Masked pixels are written as ``nodata`` (default -9999). Downloads are
idempotent: an existing output file is skipped.
"""
from __future__ import annotations

import io
import math
import os
import time

import ee
import numpy as np
import rasterio
import requests
from rasterio.windows import Window

from .grid import tiles

NODATA = -9999.0


def tile_size_px(n_bands: int, max_mb: float, bytes_per_value: int = 4) -> int:
    px = int(math.sqrt(max_mb * 1e6 / (n_bands * bytes_per_value)))
    return max(64, min(px, 4096))


def _fetch_tile(image: ee.Image, crs: str, tile: dict, max_retries: int) -> np.ndarray:
    params = {
        "format": "GEO_TIFF",
        "crs": crs,
        "crs_transform": tile["transform"],
        "dimensions": [tile["width"], tile["height"]],
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(image.getDownloadURL(params), timeout=600)
            resp.raise_for_status()
            with rasterio.open(io.BytesIO(resp.content)) as src:
                return src.read()
        except Exception as err:  # noqa: BLE001 - retry any EE/network failure
            last_err = err
            wait = 2 ** attempt
            print(f"      retry {attempt + 1}/{max_retries}: {err} (wait {wait}s)")
            time.sleep(wait)
    raise RuntimeError(f"tile failed after {max_retries} attempts: {last_err}")


def download_image(image: ee.Image, bands: list[str], grid: dict, out_path: str,
                   max_mb: float = 32, max_retries: int = 5,
                   dtype: str = "float32", nodata: float = NODATA) -> str:
    """Download ``image`` (``bands`` in order) onto ``grid`` as one GeoTIFF."""
    if os.path.exists(out_path):
        print(f"  [skip] already exists: {os.path.basename(out_path)}")
        return out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    image = image.select(bands).unmask(nodata)
    image = image.toFloat() if dtype == "float32" else image.toUint8()
    tile_px = tile_size_px(len(bands), max_mb, np.dtype(dtype).itemsize)
    tile_list = list(tiles(grid, tile_px))
    print(f"    {len(bands)} bands, {len(tile_list)} tiles of <= {tile_px} px")

    profile = {
        "driver": "GTiff", "dtype": dtype, "nodata": nodata,
        "width": grid["width"], "height": grid["height"], "count": len(bands),
        "crs": grid["crs"], "transform": rasterio.Affine(*grid["transform"]),
        "compress": "deflate", "predictor": 3 if dtype == "float32" else 2, "tiled": True,
        "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER",
    }
    tmp = out_path + ".tmp"
    with rasterio.open(tmp, "w", **profile) as dst:
        for i, tile in enumerate(tile_list, start=1):
            print(f"    tile {i}/{len(tile_list)}")
            data = _fetch_tile(image, grid["crs"], tile, max_retries)
            dst.write(data.astype(dtype),
                      window=Window(tile["col"], tile["row"], tile["width"], tile["height"]))
        for b, name in enumerate(bands, start=1):
            dst.set_band_description(b, name)
    os.replace(tmp, out_path)
    print(f"  [done] {out_path}")
    return out_path
