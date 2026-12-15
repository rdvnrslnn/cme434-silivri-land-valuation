"""Build value_points layers (CSV, GeoJSON, GPKG, SHP) from the cleaned listings table."""
import sys
from pathlib import Path
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "listings_parsed.csv"
OUT = ROOT / "data"
PROJ_CRS = "EPSG:32635"  # UTM zone 35N (Silivri)

df = pd.read_csv(SRC, dtype={"ilan_no": str})
df = df[df["use_in_model"]].copy()
df["unit_tl_m2"] = (df["fiyat_tl"] / df["m2"]).round(2)
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")
proj = gdf.to_crs(PROJ_CRS)
gdf["x"], gdf["y"] = proj.geometry.x.round(2), proj.geometry.y.round(2)

cols = ["ilan_no", "ilan_tarihi", "imar_durumu", "m2", "fiyat_tl", "emsal", "gabari",
        "tapu_durumu", "kimden", "latitude", "longitude", "x", "y", "unit_tl_m2"]
gdf = gdf[cols + ["geometry"]]
gdf.drop(columns="geometry").to_csv(OUT / "value_points.csv", index=False, encoding="utf-8")
gdf.to_file(OUT / "value_points.geojson", driver="GeoJSON")
gdf.to_file(OUT / "value_points.gpkg", layer="value_points", driver="GPKG")
shp = OUT / "shp"; shp.mkdir(exist_ok=True)
gdf.rename(columns={"imar_durumu": "imar", "tapu_durumu": "tapu", "ilan_tarihi": "tarih", "unit_tl_m2": "unit_tlm2"}).to_file(shp / "value_points.shp", encoding="utf-8")
print(f"{len(gdf)} points written to {OUT}")
