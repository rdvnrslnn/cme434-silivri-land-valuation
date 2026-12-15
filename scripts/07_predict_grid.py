"""Predict TL/m2 over a regular grid covering Silivri with the best model; write GeoTIFF, grid GeoJSON and price index."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, joblib
import rasterio
from rasterio.transform import from_origin
sys.path.insert(0, str(Path(__file__).parent))
import features_local as fl

ROOT = Path(__file__).resolve().parents[1]
CELL = int(sys.argv[1]) if len(sys.argv) > 1 else 100
model = joblib.load(ROOT / "models" / "best_model.joblib")
meta = json.loads((ROOT / "models" / "model_meta.json").read_text())
b = gpd.read_file(ROOT / "data" / "osm" / "boundary.geojson").to_crs("EPSG:32635")
minx, miny, maxx, maxy = b.total_bounds
xs = np.arange(minx + CELL / 2, maxx, CELL); ys = np.arange(maxy - CELL / 2, miny, -CELL)
XX, YY = np.meshgrid(xs, ys)
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(XX.ravel(), YY.ravel()), crs="EPSG:32635")
inside = pts.within(b.union_all()).values
with rasterio.open(ROOT / "data" / "rasters" / "rs_valid_mask_30m.tif") as _m:  # keep cells covered by the GEE rasters
    _v = np.array([v[0] for v in _m.sample(zip(pts.geometry.x, pts.geometry.y))])
inside = inside & (_v == 1)
p_in = pts[inside].to_crs("EPSG:4326")
print("cells inside:", inside.sum())
F = fl.features_for(p_in.geometry.x.values, p_in.geometry.y.values, m2=1000, imar="Tarla", tapu="Müstakil Tapulu")
for c in meta["features"]:
    if c not in F: F[c] = np.nan
pred = np.exp(model.predict(F[meta["features"]].astype(float).fillna(meta.get("fill_values", {}))))
grid = np.full(XX.size, np.nan, dtype="float32"); grid[inside] = pred
grid = grid.reshape(XX.shape)
out = ROOT / "outputs"; out.mkdir(exist_ok=True)
prof = dict(driver="GTiff", height=grid.shape[0], width=grid.shape[1], count=1, dtype="float32", crs="EPSG:32635",
            transform=from_origin(minx, maxy, CELL, CELL), nodata=np.nan, compress="deflate")
with rasterio.open(out / f"land_value_{CELL}m.tif", "w", **prof) as dst: dst.write(grid, 1)
med = float(np.nanmedian(pred))
pg = gpd.GeoDataFrame({"pred_tl_m2": pred.round(0), "index": (pred / med * 100).round(1)}, geometry=p_in.geometry.values, crs="EPSG:4326")
pg.to_file(out / f"land_value_grid_{CELL}m.gpkg", driver="GPKG")
F.assign(lon=p_in.geometry.x.values, lat=p_in.geometry.y.values).to_parquet(out / f"grid_features_{CELL}m.parquet")
print(f"median {med:.0f} TL/m2; range {pred.min():.0f}-{pred.max():.0f}")
