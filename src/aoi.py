"""Area of interest: from a vector file (``aoi.path``) or a WGS84 bbox (``aoi.bbox``)."""
from __future__ import annotations

import ee
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry


def aoi_shape(cfg: dict) -> BaseGeometry:
    """AOI as a shapely geometry in EPSG:4326."""
    path = cfg["aoi"].get("path")
    if path:
        import geopandas as gpd  # only needed when an AOI file is used

        gdf = gpd.read_file(path).to_crs("EPSG:4326")
        return gdf.union_all() if hasattr(gdf, "union_all") else gdf.unary_union
    return box(*cfg["aoi"]["bbox"])


def aoi_bounds(cfg: dict) -> tuple[float, float, float, float]:
    """(min_lon, min_lat, max_lon, max_lat) of the AOI."""
    return tuple(aoi_shape(cfg).bounds)


def aoi_ee_geometry(cfg: dict) -> ee.Geometry:
    """AOI bounding rectangle as an ``ee.Geometry`` (used for ``filterBounds``)."""
    return ee.Geometry.Rectangle(list(aoi_bounds(cfg)), proj="EPSG:4326", geodesic=False)
