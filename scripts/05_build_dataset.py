"""Join ad details, OSM accessibility and (if available) GEE remote-sensing features into the regression dataset."""
from pathlib import Path
import pandas as pd, geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
_b = pd.read_csv(D / "value_points.csv", dtype={"ilan_no": str})
vp = gpd.GeoDataFrame(_b, geometry=gpd.points_from_xy(_b.longitude, _b.latitude), crs="EPSG:4326")
osm = pd.read_csv(D / "osm_features.csv", dtype={"ilan_no": str})
df = vp.merge(osm, on="ilan_no", how="left")
gee_p = D / "gee_features.csv"
if gee_p.exists():
    gee = pd.read_csv(gee_p, dtype={"ilan_no": str})
    df = df.merge(gee, on="ilan_no", how="left")
    print("GEE features joined:", [c for c in gee.columns if c != "ilan_no"])
else:
    print("gee_features.csv not found: dataset built without remote-sensing features")

# encoded ad details
df["log_m2"] = (df["m2"]).clip(lower=1).pipe(lambda s: s.apply(__import__("math").log))
df["imar_group"] = df["imar_durumu"].replace({"Tarla + Bağ": "Tarla", "Bağ & Bahçe": "Bağ-Bahçe", "Arazi": "Tarla", "Muhtelif": "Tarla",
                                              "Toplu Konut": "Konut", "Ticari + Konut": "Konut", "Özel Kullanım": "Diğer"})
df["imarli"] = df["imar_group"].isin(["Konut", "Villa"]).astype(int)
df["tapu_mustakil"] = (df["tapu_durumu"] == "Müstakil Tapulu").astype(int)
df["tapu_hisseli"] = df["tapu_durumu"].str.contains("Hisseli").astype(int)
for k in ["Tarla", "Konut", "Villa", "Bağ-Bahçe"]:
    df[f"imar_{k.lower().replace('ğ','g').replace('ç','c').replace('-','_')}"] = (df["imar_group"] == k).astype(int)

gpd.GeoDataFrame(df, geometry="geometry", crs=vp.crs).to_file(D / "value_points.gpkg", layer="value_points", driver="GPKG")
df.drop(columns="geometry").to_csv(D / "regression_dataset.csv", index=False)
print(df.shape)
