"""The single canonical pixel grid that every output is aligned to.

If a label raster is configured and exists, the grid IS that raster's grid
(CRS + affine transform + size), so the labels are never resampled and every
feature is aggregated onto exactly the labelled pixels. The grid may be
geographic (the JRC labels are EPSG:4326 at 0.00025 deg, ~27 m); ``res`` is then
in degrees, and ``metric_crs`` gives a metre-based CRS for distances. Otherwise the grid is
built from the AOI bbox at ``resolution`` metres in ``crs`` (``auto`` = UTM zone
of the AOI centroid), snapped outward to whole pixels.

A grid is a plain dict::

    {"crs", "res", "transform": [a, b, c, d, e, f], "width", "height",
     "xmin", "ymin", "xmax", "ymax"}

where ``transform`` is the GDAL/Earth Engine affine (top-left origin, north-up).
"""
from __future__ import annotations

import math
import os

import ee
import rasterio
from pyproj import CRS, Transformer

from .aoi import aoi_bounds


def utm_crs(lon: float, lat: float) -> str:
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32700 if lat < 0 else 32600) + zone}"


def _make_grid(crs: str, res: float, xmin: float, ymin: float, xmax: float, ymax: float) -> dict:
    width = int(round((xmax - xmin) / res))
    height = int(round((ymax - ymin) / res))
    return {
        "crs": crs, "res": res,
        "transform": [res, 0.0, xmin, 0.0, -res, ymax],
        "width": width, "height": height,
        "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
    }


def _project_bbox(bbox: tuple, crs: str) -> tuple[float, float, float, float]:
    """Densified transform of a lon/lat bbox into ``crs`` -> (xmin, ymin, xmax, ymax)."""
    min_lon, min_lat, max_lon, max_lat = bbox
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = [], []
    n = 50
    for i in range(n + 1):
        f = i / n
        lon = min_lon + f * (max_lon - min_lon)
        lat = min_lat + f * (max_lat - min_lat)
        for pt in [(lon, min_lat), (lon, max_lat), (min_lon, lat), (max_lon, lat)]:
            x, y = tr.transform(*pt)
            xs.append(x)
            ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


def grid_from_aoi(cfg: dict) -> dict:
    bbox = aoi_bounds(cfg)
    res = cfg["resolution"]
    crs = cfg["crs"]
    if crs == "auto":
        crs = utm_crs((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    x0, y0, x1, y1 = _project_bbox(bbox, crs)
    return _make_grid(
        crs, res,
        math.floor(x0 / res) * res, math.floor(y0 / res) * res,
        math.ceil(x1 / res) * res, math.ceil(y1 / res) * res,
    )


def grid_from_raster(path: str) -> dict:
    with rasterio.open(path) as src:
        crs = CRS.from_user_input(src.crs)
        t = src.transform
        if t.b != 0 or t.d != 0 or abs(t.a) != abs(t.e):
            raise ValueError(f"Label raster {path} must be north-up with square pixels")
        epsg = crs.to_epsg()
        crs_str = f"EPSG:{epsg}" if epsg else crs.to_wkt()
        b = src.bounds
        grid = _make_grid(crs_str, t.a, b.left, b.bottom, b.right, b.top)
        grid["transform"] = [t.a, t.b, t.c, t.d, t.e, t.f]
        grid["width"], grid["height"] = src.width, src.height
        return grid


def target_grid(cfg: dict) -> dict:
    """The canonical grid: the label raster's, else the label template's, else the AOI's."""
    for key in ("path", "template"):
        path = cfg["labels"].get(key)
        if path and os.path.exists(path):
            return grid_from_raster(path)
    return grid_from_aoi(cfg)


def subgrid(grid: dict, bbox: tuple) -> tuple[dict, int, int]:
    """Part of ``grid`` covering a lon/lat ``bbox``, snapped to its pixels.

    Returns ``(sub_grid, col_off, row_off)``, offsets in pixels of the parent.
    """
    res = grid["res"]
    x0, y0, x1, y1 = _project_bbox(bbox, grid["crs"])
    col0 = max(0, math.floor((x0 - grid["xmin"]) / res))
    col1 = min(grid["width"], math.ceil((x1 - grid["xmin"]) / res))
    row0 = max(0, math.floor((grid["ymax"] - y1) / res))
    row1 = min(grid["height"], math.ceil((grid["ymax"] - y0) / res))
    if col1 <= col0 or row1 <= row0:
        raise ValueError(f"bbox {bbox} does not overlap the grid")
    sub = _make_grid(
        grid["crs"], res,
        grid["xmin"] + col0 * res, grid["ymax"] - row1 * res,
        grid["xmin"] + col1 * res, grid["ymax"] - row0 * res,
    )
    return sub, col0, row0


def tiles(grid: dict, tile_px: int):
    """Yield origin-aligned tiles covering the grid."""
    res = grid["res"]
    for row_off in range(0, grid["height"], tile_px):
        for col_off in range(0, grid["width"], tile_px):
            yield {
                "col": col_off, "row": row_off,
                "width": min(tile_px, grid["width"] - col_off),
                "height": min(tile_px, grid["height"] - row_off),
                "transform": [res, 0.0, grid["xmin"] + col_off * res,
                              0.0, -res, grid["ymax"] - row_off * res],
            }


def ee_projection(grid: dict) -> ee.Projection:
    """The grid as an Earth Engine projection (CRS + transform)."""
    return ee.Projection(grid["crs"], grid["transform"])


def is_geographic(grid: dict) -> bool:
    return CRS.from_user_input(grid["crs"]).is_geographic


def metric_crs(grid: dict) -> str:
    """A metre-based CRS for the grid: itself if projected, else EASE-Grid 2.0
    global equal-area (EPSG:6933), so spatial blocks have equal area."""
    return "EPSG:6933" if is_geographic(grid) else grid["crs"]


def nominal_res_m(grid: dict) -> float:
    """Approximate pixel size in metres (at the grid centre for a geographic grid)."""
    if not is_geographic(grid):
        return grid["res"]
    lat = (grid["ymin"] + grid["ymax"]) / 2
    return grid["res"] * 111_320 * math.sqrt(math.cos(math.radians(lat)))


def describe(grid: dict) -> str:
    unit = "deg" if is_geographic(grid) else "m"
    approx = f", ~{nominal_res_m(grid):.0f} m" if is_geographic(grid) else ""
    return f"{grid['width']} x {grid['height']} px @ {grid['res']} {unit}{approx} ({grid['crs']})"
