"""Backend logic for the web app: prediction, validation of uploads, retraining. Runs fully locally."""
import sys, json, datetime, io
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, joblib
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import features_local as fl  # noqa: E402

DATA, MODELS, OUT = ROOT / "data", ROOT / "models", ROOT / "outputs"
REQUIRED = ["latitude", "longitude", "m2", "fiyat_tl", "imar_durumu", "tapu_durumu"]
IMAR_MAP = {"Tarla + Bağ": "Tarla", "Bağ & Bahçe": "Bağ-Bahçe", "Bağ & Bağçe": "Bağ-Bahçe", "Arazi": "Tarla", "Muhtelif": "Tarla",
            "Toplu Konut": "Konut", "Ticari + Konut": "Konut", "Özel Kullanım": "Diğer"}


def load_model():
    meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
    return joblib.load(MODELS / "best_model.joblib"), meta


def boundary():
    return gpd.read_file(DATA / "osm" / "boundary.geojson")


def imar_group(s):
    return IMAR_MAP.get(s, s)


def predict_points(model, meta, lon, lat, m2=1000, imar="Tarla", tapu="Müstakil Tapulu", extra_layers=None):
    imar = [imar_group(i) for i in np.atleast_1d(imar)] if not isinstance(imar, str) else imar_group(imar)
    F = fl.features_for(lon, lat, m2=m2, imar=imar, tapu=tapu, extra_layers=extra_layers)
    for c in meta["features"]:
        if c not in F:
            F[c] = np.nan
    X = F[meta["features"]].astype(float).fillna(meta.get("fill_values", {}))
    return np.exp(model.predict(X)), F


def predict_grid(model, meta, cell=100):
    F = pd.read_parquet(OUT / f"grid_features_{cell}m.parquet")
    for c in meta["features"]:
        if c not in F:
            F[c] = np.nan
    pred = np.exp(model.predict(F[meta["features"]].astype(float).fillna(meta.get("fill_values", {}))))
    return F[["lon", "lat"]].assign(pred_tl_m2=pred)


# ---------- upload validation ----------
def read_upload(file, name):
    if name.lower().endswith(".csv"):
        df = pd.read_csv(file)
    elif name.lower().endswith((".geojson", ".json")):
        g = gpd.read_file(file)
        if not (g.geom_type == "Point").all():
            raise ValueError("GeoJSON yalnızca Point geometrisi içermeli.")
        g = g.to_crs("EPSG:4326") if g.crs else g.set_crs("EPSG:4326")
        df = pd.DataFrame(g.drop(columns="geometry"))
        df["longitude"], df["latitude"] = g.geometry.x, g.geometry.y
    else:
        raise ValueError("Yalnızca .csv veya .geojson dosyası yüklenebilir.")
    return df


def validate_listings(df):
    errors = []
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        return None, [f"Eksik sütun(lar): {', '.join(miss)}. Şablonu kullanın."]
    df = df.copy()
    for c in ["latitude", "longitude", "m2", "fiyat_tl"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[c].isna()
        if bad.any():
            errors.append(f"'{c}' sütununda sayısal olmayan değer: satır {', '.join(map(str, (df.index[bad] + 2)[:10]))}")
    if (df["m2"] <= 0).any() or (df["fiyat_tl"] <= 0).any():
        errors.append("m2 ve fiyat_tl sıfırdan büyük olmalı.")
    if not df["latitude"].between(-90, 90).all() or not df["longitude"].between(-180, 180).all():
        errors.append("Koordinatlar geçersiz (enlem/boylam aralık dışı). WGS84 ondalık derece kullanın.")
    if not errors:
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")
        inside = g.within(boundary().union_all())
        if (~inside).any():
            errors.append(f"{(~inside).sum()} nokta Silivri ilçe sınırı dışında: satır {', '.join(map(str, (df.index[~inside] + 2)[:10]))}")
    if errors:
        return None, errors
    df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]
    if "ilan_no" not in df.columns:
        df["ilan_no"] = [f"new_{datetime.datetime.now():%Y%m%d%H%M%S}_{i}" for i in range(len(df))]
    df["ilan_no"] = df["ilan_no"].astype(str)
    return df, []


def validate_layer(file, name):
    if not name.lower().endswith((".geojson", ".json")):
        return None, ["Özellik katmanı GeoJSON olmalı."]
    g = gpd.read_file(file)
    if g.empty:
        return None, ["Dosya boş."]
    g = g.to_crs("EPSG:4326") if g.crs else g.set_crs("EPSG:4326")
    if not g.intersects(boundary().union_all().buffer(0.05)).any():
        return None, ["Katman çalışma alanıyla kesişmiyor."]
    return g, []


# ---------- retraining ----------
def make_model(name, p):
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=42, n_jobs=-1, **p)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=42, n_jobs=4, verbosity=0, **p)
    from lightgbm import LGBMRegressor
    return LGBMRegressor(random_state=42, verbose=-1, **p)


def build_training_table(new_df=None):
    base = pd.read_csv(DATA / "regression_dataset.csv", dtype={"ilan_no": str})
    extra_p = DATA / "uploaded_listings.csv"
    frames = [base]
    added = pd.read_csv(extra_p, dtype={"ilan_no": str}) if extra_p.exists() else None
    if new_df is not None:
        _, F = predict_points(*load_model(), new_df.longitude.values, new_df.latitude.values,
                              m2=new_df.m2.values, imar=new_df.imar_durumu.values, tapu=new_df.tapu_durumu.values)
        nd = pd.concat([new_df.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
        g = gpd.GeoSeries(gpd.points_from_xy(nd.longitude, nd.latitude), crs="EPSG:4326").to_crs("EPSG:32635")
        nd["x"], nd["y"] = g.x.values, g.y.values
        added = pd.concat([added, nd], ignore_index=True) if added is not None else nd
        added.to_csv(extra_p, index=False)
    if added is not None:
        frames.append(added)
    return pd.concat(frames, ignore_index=True)


def retrain(df, meta, block=3000):
    feats = meta["features"]
    X = df[feats].astype(float); y = np.log(df["unit_tl_m2"].values)
    X = X.fillna(X.median())
    groups = (np.floor(df["x"] / block).astype(int).astype(str) + "_" + np.floor(df["y"] / block).astype(int).astype(str)).values
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        pred[te] = make_model(meta["model"], meta["params"]).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    model = make_model(meta["model"], meta["params"]).fit(X, y)
    new = dict(meta)
    new.update({"r2_log": float(r2_score(y, pred)), "r2_tl": float(r2_score(np.exp(y), np.exp(pred))),
                "rmse_tl_m2": float(mean_squared_error(np.exp(y), np.exp(pred)) ** 0.5), "n_train": int(len(y)),
                "version": datetime.datetime.now().strftime("v%Y%m%d-%H%M%S"),
                "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "median_unit_tl_m2": float(np.median(np.exp(y))), "fill_values": X.median().to_dict()})
    # archive previous version, save new
    arch = MODELS / "history"; arch.mkdir(exist_ok=True)
    (arch / f"{meta['version']}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    joblib.dump(model, MODELS / "best_model.joblib")
    (MODELS / "model_meta.json").write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
    return model, new


def template_csv():
    return pd.DataFrame([{"ilan_no": "123456789", "ilan_tarihi": "15.12.2026", "latitude": 41.12, "longitude": 28.25, "m2": 500,
                          "fiyat_tl": 1500000, "imar_durumu": "Tarla", "tapu_durumu": "Müstakil Tapulu"}]).to_csv(index=False).encode("utf-8")
