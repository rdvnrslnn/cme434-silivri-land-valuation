"""Compute GIS / accessibility features (distances in metres) for points from local OSM layers.
Used both for the training dataset and inside the web app (any location), so no external API is needed."""
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
OSM = ROOT / "data" / "osm"
CRS = "EPSG:32635"
CITY_CENTRE = (28.2464, 41.0739)  # Silivri town centre (lon, lat)

def load(name, query=None):
    p = OSM / f"{name}.geojson"
    if not p.exists():
        return None
    g = gpd.read_file(p)
    if query is not None:
        g = g[g["kind"].isin(query)]
    return g.to_crs(CRS) if len(g) else None

def layers():
    L = {
        "dist_motorway": load("main_roads", ["motorway", "trunk"]),
        "dist_main_road": load("main_roads", ["motorway", "trunk", "primary", "secondary"]),
        "dist_local_road": load("all_roads"),
        "dist_school": load("schools"),
        "dist_hospital": load("hospitals"),
        "dist_park": load("parks"),
        "dist_bus_stop": load("transit", ["bus_stop"]),
        "dist_rail_station": load("transit", ["station", "halt"]),
        "dist_coast": load("coastline"),
        "dist_water": load("rivers"),
        "dist_village": load("places", ["village", "town", "suburb", "neighbourhood"]),
    }
    L["dist_city_centre"] = gpd.GeoDataFrame(geometry=[Point(*CITY_CENTRE)], crs="EPSG:4326").to_crs(CRS)
    return {k: v for k, v in L.items() if v is not None}

def compute(points: gpd.GeoDataFrame, L=None) -> pd.DataFrame:
    L = L or layers()
    pts = points.to_crs(CRS)
    out = pd.DataFrame(index=points.index)
    for name, g in L.items():
        j = gpd.sjoin_nearest(pts[["geometry"]], g[["geometry"]], distance_col="d", how="left")
        out[name] = j.groupby(level=0)["d"].min().round(1)
    sch = L.get("dist_school")
    if sch is not None:  # count of schools within 2 km
        out["n_school_2km"] = pts.geometry.apply(lambda p: int(sch.distance(p).lt(2000).sum()))
    return out

if __name__ == "__main__":
    _b = pd.read_csv(ROOT / "data" / "value_points.csv", dtype={"ilan_no": str})
    vp = gpd.GeoDataFrame(_b, geometry=gpd.points_from_xy(_b.longitude, _b.latitude), crs="EPSG:4326")
    f = compute(vp)
    f.insert(0, "ilan_no", vp["ilan_no"].values)
    f.to_csv(ROOT / "data" / "osm_features.csv", index=False)
    print(f.describe().T[["mean", "min", "max"]])
