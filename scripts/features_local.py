"""Local feature engine: computes every model feature for any location from layers stored in the backend
(OSM vectors in data/osm, GEE rasters in data/rasters). No external service is called."""
from pathlib import Path
import math
import numpy as np, pandas as pd, geopandas as gpd
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
RASTERS = ROOT / "data" / "rasters"
_spec = importlib.util.spec_from_file_location("osmf", Path(__file__).with_name("04_osm_features.py"))
osmf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(osmf)

RASTER_BANDS = {  # file -> band names (order as exported from GEE)
    "rs_s2_wc_30m.tif": ["ndvi", "ndbi", "mndwi", "built_share", "tree_share", "crop_share"],
    "rs_dem_30m.tif": ["elevation", "slope"],
    "rs_ntl_ghsl_100m.tif": ["ntl", "built_change"],
    "rs_landcover_30m.tif": ["landcover"],
}
IMAR_GROUPS = ["Tarla", "Konut", "Villa", "Bağ-Bahçe", "Diğer"]
TAPU = ["Müstakil Tapulu", "Hisseli Tapu", "Kooperatif Hisseli Tapu", "Kayıt Yok"]

_L = None
def osm_layers():
    global _L
    if _L is None:
        _L = osmf.layers()
    return _L

def sample_rasters(gdf):
    out = pd.DataFrame(index=gdf.index)
    try:
        import rasterio
    except ImportError:
        return out
    for f, bands in RASTER_BANDS.items():
        p = RASTERS / f
        if not p.exists():
            continue
        with rasterio.open(p) as src:
            pts = gdf.to_crs(src.crs)
            vals = np.array(list(src.sample(zip(pts.geometry.x, pts.geometry.y))), dtype=float)
            if src.nodata is not None:
                vals[vals == src.nodata] = np.nan
        for i, b in enumerate(bands):
            out[b] = vals[:, i]
    return out

def ad_features(m2=1000, imar="Tarla", tapu="Müstakil Tapulu"):
    return {"log_m2": math.log(max(m2, 1)), "imarli": int(imar in ("Konut", "Villa")),
            "tapu_mustakil": int(tapu == "Müstakil Tapulu"), "tapu_hisseli": int("Hisseli" in tapu),
            "imar_tarla": int(imar == "Tarla"), "imar_konut": int(imar == "Konut"),
            "imar_villa": int(imar == "Villa"), "imar_bag_bahce": int(imar == "Bağ-Bahçe")}

def features_for(lon, lat, m2=1000, imar="Tarla", tapu="Müstakil Tapulu", extra_layers=None):
    """lon/lat arrays (or scalars) -> DataFrame with all features."""
    lon, lat = np.atleast_1d(lon), np.atleast_1d(lat)
    g = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    L = dict(osm_layers())
    if extra_layers:
        for k, v in extra_layers.items():  # scenario: e.g. add a new park / station
            L[k] = pd.concat([L[k], v.to_crs(L[k].crs)], ignore_index=True) if k in L else v.to_crs("EPSG:32635")
    f = osmf.compute(g, L)
    f = pd.concat([f, sample_rasters(g)], axis=1)
    m2 = np.broadcast_to(m2, len(g)); imar = np.broadcast_to(np.array(imar, dtype=object), len(g)); tapu = np.broadcast_to(np.array(tapu, dtype=object), len(g))
    ad = pd.DataFrame([ad_features(a, b, c) for a, b, c in zip(m2, imar, tapu)], index=g.index)
    return pd.concat([ad, f], axis=1)
