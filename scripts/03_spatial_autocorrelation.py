"""Global Moran's I and LISA for unit land value (TL/m2)."""
from pathlib import Path
import numpy as np, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local

ROOT = Path(__file__).resolve().parents[1]
g = gpd.read_file(ROOT / "data" / "value_points.gpkg").to_crs("EPSG:32635")
y = np.log(g["unit_tl_m2"].values)
w = KNN.from_dataframe(g, k=8); w.transform = "r"
mi = Moran(y, w, permutations=999)
print(f"Global Moran's I (log TL/m2, KNN k=8): I={mi.I:.3f}, z={mi.z_sim:.2f}, p={mi.p_sim:.3f}")
lisa = Moran_Local(y, w, permutations=999, seed=42)
lab = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
g["lisa"] = [lab[q] if p < 0.05 else "Not significant" for q, p in zip(lisa.q, lisa.p_sim)]
print(g["lisa"].value_counts().to_string())
col = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "Low-High": "#abd9e9", "High-Low": "#fdae61", "Not significant": "#d9d9d9"}
fig, ax = plt.subplots(figsize=(9, 7))
for k, c in col.items():
    s = g[g.lisa == k]
    if len(s): s.plot(ax=ax, color=c, markersize=22, edgecolor="k", linewidth=0.3, label=f"{k} ({len(s)})")
ax.set_title(f"LISA – arsa birim değeri (TL/m²), Silivri\nGlobal Moran's I = {mi.I:.3f}, p = {mi.p_sim:.3f}")
ax.legend(loc="lower left"); ax.set_axis_off()
out = ROOT / "outputs"; out.mkdir(exist_ok=True)
fig.savefig(out / "lisa_map.png", dpi=150, bbox_inches="tight")
g[["ilan_no", "lisa"]].to_csv(out / "lisa_clusters.csv", index=False)
(out / "morans_i.txt").write_text(f"I={mi.I:.4f}\nz={mi.z_sim:.3f}\np={mi.p_sim:.4f}\nweights=KNN k=8 row-standardised\nvariable=log(unit_tl_m2)\n")
