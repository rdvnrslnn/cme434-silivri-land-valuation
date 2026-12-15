"""Train and compare RF, XGBoost and LightGBM with spatial block cross-validation; tune; explain best model with SHAP."""
from pathlib import Path
import json, itertools, datetime
import numpy as np, pandas as pd, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import shap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
MOD = ROOT / "models"; MOD.mkdir(exist_ok=True)
df = pd.read_csv(ROOT / "data" / "regression_dataset.csv", dtype={"ilan_no": str})

AD = ["log_m2", "imarli", "tapu_mustakil", "tapu_hisseli", "imar_tarla", "imar_konut", "imar_villa", "imar_bag_bahce"]
OSM = [c for c in df.columns if c.startswith("dist_")] + ["n_school_2km"]
RS = [c for c in ["ndvi", "ndbi", "mndwi", "ntl", "elevation", "slope", "built_share", "tree_share", "crop_share", "built_change", "landcover"] if c in df.columns]
FEATURES = AD + OSM + RS
X = df[FEATURES].astype(float)
MEDIANS = X.median().to_dict()
X = X.fillna(MEDIANS)
y = np.log(df["unit_tl_m2"].values)  # train on log price, report RMSE in TL/m2

# spatial blocks: 3 km grid cells -> GroupKFold (5 folds)
BLOCK = 3000
groups = (np.floor(df["x"] / BLOCK).astype(int).astype(str) + "_" + np.floor(df["y"] / BLOCK).astype(int).astype(str)).values
cv = GroupKFold(n_splits=5)

def make(name, p):
    if name == "RandomForest": return RandomForestRegressor(random_state=42, n_jobs=-1, **p)
    if name == "XGBoost": return XGBRegressor(random_state=42, n_jobs=4, verbosity=0, **p)
    if name == "LightGBM": return LGBMRegressor(random_state=42, verbose=-1, **p)

GRIDS = {
    "RandomForest": {"n_estimators": [300, 600], "max_depth": [None, 10], "min_samples_leaf": [1, 3, 5], "max_features": [0.33, 0.6]},
    "XGBoost": {"n_estimators": [300, 600], "max_depth": [3, 5], "learning_rate": [0.03, 0.08], "subsample": [0.8], "colsample_bytree": [0.6, 0.9], "min_child_weight": [1, 5]},
    "LightGBM": {"n_estimators": [300, 600], "num_leaves": [7, 15], "learning_rate": [0.03, 0.08], "min_child_samples": [5, 15], "subsample": [0.8], "subsample_freq": [1], "colsample_bytree": [0.6, 0.9]},
}

def evaluate(name, p):
    pred = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        m = make(name, p).fit(X.iloc[tr], y[tr]); pred[te] = m.predict(X.iloc[te])
    yt, yp = np.exp(y), np.exp(pred)
    return r2_score(y, pred), r2_score(yt, yp), mean_squared_error(yt, yp) ** 0.5, pred

rows, best = [], {}
for name, grid in GRIDS.items():
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        r2l, r2, rmse, pred = evaluate(name, p)
        rows.append({"model": name, "params": json.dumps(p), "r2_log": r2l, "r2_tl": r2, "rmse_tl_m2": rmse})
        if name not in best or r2l > best[name]["r2_log"]:
            best[name] = {"params": p, "r2_log": r2l, "r2_tl": r2, "rmse_tl_m2": rmse, "pred": pred}
    print(f"{name}: best R2(log)={best[name]['r2_log']:.3f} RMSE={best[name]['rmse_tl_m2']:.0f} TL/m2")

pd.DataFrame(rows).sort_values(["model", "r2_log"], ascending=[True, False]).to_csv(OUT / "tuning_results.csv", index=False)
comp = pd.DataFrame([{"model": k, "R2 (log)": v["r2_log"], "R2 (TL/m2)": v["r2_tl"], "RMSE (TL/m2)": v["rmse_tl_m2"], "best params": json.dumps(v["params"])} for k, v in best.items()]).sort_values("R2 (log)", ascending=False)
comp.to_csv(OUT / "model_comparison.csv", index=False)
print(comp.to_string(index=False))

win = comp.iloc[0]["model"]; p = best[win]["params"]
final = make(win, p).fit(X, y)
version = datetime.datetime.now().strftime("v%Y%m%d-%H%M")
meta = {"model": win, "params": p, "features": FEATURES, "target": "log(unit_tl_m2)", "cv": f"GroupKFold(5) on {BLOCK} m spatial blocks",
        "r2_log": best[win]["r2_log"], "r2_tl": best[win]["r2_tl"], "rmse_tl_m2": best[win]["rmse_tl_m2"], "n_train": len(y), "version": version,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"), "median_unit_tl_m2": float(np.median(np.exp(y))), "fill_values": MEDIANS}
joblib.dump(final, MOD / "best_model.joblib"); (MOD / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

# observed vs predicted (CV)
fig, ax = plt.subplots(figsize=(5, 5)); yt, yp = np.exp(y), np.exp(best[win]["pred"])
ax.scatter(yt, yp, s=10, alpha=.6); lim = [0, np.percentile(yt, 99)]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("Gözlenen TL/m²"); ax.set_ylabel("Tahmin (mekânsal CV) TL/m²"); ax.set_title(win)
fig.savefig(OUT / "obs_vs_pred.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# SHAP
ex = shap.TreeExplainer(final); sv = ex.shap_values(X)
plt.figure(); shap.summary_plot(sv, X, show=False, max_display=20); plt.tight_layout(); plt.savefig(OUT / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
plt.figure(); shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=20); plt.tight_layout(); plt.savefig(OUT / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()
pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False).to_csv(OUT / "shap_importance.csv", header=["mean_abs_shap"])
print("saved", win, version)
