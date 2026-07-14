from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import geopandas as gpd
import osmnx as ox
import networkx as nx


@dataclass(frozen=True)
class PlaceData:
    place_name: str
    centroid_xy: Tuple[float, float]  # in projected CRS meters
    crs_projected: gpd.GeoSeries  # CRS object (GeoSeries holds metadata only)


def _ensure_polygon_geometries(buildings: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # Keep only polygons/multipolygons and explode multipolygons into single parts.
    buildings = buildings[buildings.geometry.notna()].copy()
    buildings = buildings[buildings.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if len(buildings) == 0:
        return buildings
    buildings = buildings.explode(ignore_index=True)
    # Some geopandas versions return MultiPolygon explode results as geometry type Polygon.
    return buildings[buildings.geometry.notna()].copy()


def load_place_centroid(place_name: str) -> Tuple[float, float, object]:
    """
    Load the place boundary/geometry and compute its centroid in a projected CRS (meters).
    """
    place_gdf = ox.geocode_to_gdf(place_name)
    # OSMnx v2.x projects via the `projection` submodule.
    place_gdf = ox.projection.project_gdf(place_gdf)
    centroid = place_gdf.geometry.centroid.iloc[0]
    crs_projected = place_gdf.crs
    return float(centroid.x), float(centroid.y), crs_projected


def load_buildings_from_osm(place_name: str) -> gpd.GeoDataFrame:
    """
    Download OpenStreetMap building footprints and return them projected into meters.
    """
    # geometries_from_place returns many tag types; we filter to building footprints.
    # osmnx v2.x provides `features_from_place`.
    buildings = ox.features_from_place(place_name, tags={"building": True})
    buildings = ox.projection.project_gdf(buildings)
    buildings = _ensure_polygon_geometries(buildings)
    buildings = buildings[~buildings.geometry.is_empty].copy()
    return buildings


def get_place_and_buildings(place_name: str) -> Tuple[Tuple[float, float], object, gpd.GeoDataFrame]:
    """
    Convenience wrapper: centroid + projected CRS + buildings (projected).
    """
    cx, cy, crs_projected = load_place_centroid(place_name)
    buildings_proj = load_buildings_from_osm(place_name)
    return (cx, cy), crs_projected, buildings_proj


def load_road_graph_from_osm(
    place_name: str,
    network_type: str = "drive",
) -> nx.MultiDiGraph:
    """
    Load an OSM road network graph (projected into meters).

    Note: for the thesis prototype this is optional and used to bias the
    population-density simulation toward areas near roads.
    """
    G = ox.graph_from_place(place_name, network_type=network_type, simplify=True)
    G = ox.project_graph(G)
    return G

