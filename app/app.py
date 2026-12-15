"""Silivri Arsa Değerleme – Web GIS Karar Destek Sistemi (Streamlit + Folium). Run: streamlit run app/app.py"""
import io, json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import streamlit as st
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
from branca.colormap import LinearColormap
from shapely.geometry import Point

import config as C
import engine as E

st.set_page_config(page_title="Silivri Arsa Değerleme", page_icon="🗺️", layout="wide")


# ---------------- header on every page ----------------
def header():
    st.markdown(f"### {C.PROJECT_TITLE}")
    members = " · ".join(f"{n} ({no})" for n, no in C.GROUP_MEMBERS)
    st.caption(f"{C.COURSE}  |  **Grup:** {members}  |  **Supervisor:** {C.SUPERVISOR}  |  [GitHub]({C.REPO_URL}) · DOI [{C.DOI}](https://doi.org/{C.DOI})")
    st.warning(C.DISCLAIMER, icon="⚠️")


def value_class(r):
    return "Fırsat (düşük fiyat)" if r < 1 - C.FAIR_BAND else ("Pahalı" if r > 1 + C.FAIR_BAND else "Makul")


@st.cache_resource
def model_bundle(_v):
    return E.load_model()


@st.cache_data
def listings(_v):
    df = pd.read_csv(E.DATA / "regression_dataset.csv", dtype={"ilan_no": str})
    up = E.DATA / "uploaded_listings.csv"
    if up.exists():
        df = pd.concat([df, pd.read_csv(up, dtype={"ilan_no": str})], ignore_index=True)
    df["imar_group"] = df["imar_durumu"].map(E.imar_group)
    m, meta = model_bundle(_v)
    df["pred"] = E.predict_points(m, meta, df.longitude.values, df.latitude.values, df.m2.values, df.imar_durumu.values, df.tapu_durumu.values)[0]
    df["ratio"] = df.unit_tl_m2 / df.pred
    df["class"] = df.ratio.map(value_class)
    return df


@st.cache_data
def grid(_v, cell=100):
    m, meta = model_bundle(_v)
    g = E.predict_grid(m, meta, cell)
    g["index"] = g["pred_tl_m2"] / g["pred_tl_m2"].median() * 100
    return g


@st.cache_data
def boundary_json():
    return E.boundary().to_json()


def mtime():
    return (E.MODELS / "model_meta.json").stat().st_mtime


V = mtime()
model, meta = model_bundle(V)
df = listings(V)
G = grid(V)


def base_map(basemap=True, zoom=11):
    m = folium.Map(location=[41.18, 28.22], zoom_start=zoom, tiles="OpenStreetMap" if basemap else None, control_scale=True)
    folium.GeoJson(boundary_json(), name="Silivri sınırı", style_function=lambda f: {"color": "#c00", "weight": 2, "fillOpacity": 0}).add_to(m)
    return m


STOPS = np.array([[44, 123, 182], [171, 217, 233], [255, 255, 191], [253, 174, 97], [215, 25, 28]], dtype=float)


@st.cache_data
def overlay_image(_v, col, lo, hi, res=0.0012):
    """Rasterise the grid to an RGBA image (vectorised, cached)."""
    vals = G[col].to_numpy()
    t = np.clip((vals - lo) / (hi - lo), 0, 1) * (len(STOPS) - 1)
    i = np.minimum(t.astype(int), len(STOPS) - 2); f = (t - i)[:, None]
    rgb = (STOPS[i] * (1 - f) + STOPS[i + 1] * f).astype(np.uint8)
    nx, ny = int((G.lon.max() - G.lon.min()) / res) + 1, int((G.lat.max() - G.lat.min()) / res) + 1
    ix = ((G.lon - G.lon.min()) / res).astype(int).clip(0, nx - 1).to_numpy(); iy = ((G.lat.max() - G.lat) / res).astype(int).clip(0, ny - 1).to_numpy()
    img = np.zeros((ny, nx, 4), dtype=np.uint8)
    img[iy, ix, :3] = rgb; img[iy, ix, 3] = 190
    return img


def add_index_layer(m, col="index", show=True):
    vals = G[col]
    lo, hi = np.nanpercentile(vals, 2), np.nanpercentile(vals, 98)
    cmap = LinearColormap(["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"], vmin=lo, vmax=hi,
                          caption="Arsa fiyat endeksi (çalışma alanı medyanı = 100)" if col == "index" else "Tahmini TL/m²")
    img = overlay_image(V, col, lo, hi)
    folium.raster_layers.ImageOverlay(img, bounds=[[G.lat.min(), G.lon.min()], [G.lat.max(), G.lon.max()]], name=cmap.caption, show=show,
                                      mercator_project=True).add_to(m)
    cmap.add_to(m)


header()
tabs = st.tabs(["🗺️ Harita & değer sorgu", "💰 Adil fiyat kontrolü", "🔎 Bütçeye göre arama", "🧪 Senaryo", "⬆️ Veri yükle & modeli güncelle", "⬇️ İndir", "ℹ️ Model"])

# ---------------- 1. map ----------------
with tabs[0]:
    c1, c2 = st.columns([1, 3])
    with c1:
        basemap = st.checkbox("Çevrimiçi altlık harita (isteğe bağlı)", True)
        layer = st.radio("Katman", ["Fiyat endeksi (medyan=100)", "Tahmini TL/m²", "Yalnızca ilanlar"])
        imar_sel = st.multiselect("İmar durumu", sorted(df.imar_group.dropna().unique()), default=sorted(df.imar_group.dropna().unique()))
        cls_sel = st.multiselect("Değer sınıfı", ["Fırsat (düşük fiyat)", "Makul", "Pahalı"], default=["Fırsat (düşük fiyat)", "Makul", "Pahalı"])
        st.markdown("**Haritada bir noktaya tıklayın**: o konumdaki 1000 m² müstakil tarla için tahmini değer gösterilir.")
    with c2:
        m = base_map(basemap)
        if layer != "Yalnızca ilanlar":
            add_index_layer(m, "index" if layer.startswith("Fiyat") else "pred_tl_m2")
        colors = {"Fırsat (düşük fiyat)": "green", "Makul": "blue", "Pahalı": "red"}
        sub = df[df.imar_group.isin(imar_sel) & df["class"].isin(cls_sel)].rename(columns={"class": "vclass"})
        fg = folium.FeatureGroup("İlanlar")
        for r in sub.itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=4, color=colors.get(r.vclass, "blue"),
                                fill=True, fill_opacity=.8,
                                popup=folium.Popup(f"<b>İlan</b> {r.ilan_no}<br>İmar: {r.imar_durumu}<br>Tapu: {r.tapu_durumu}<br>Alan: {r.m2:,.0f} m²<br>"
                                                   f"Fiyat: {r.fiyat_tl:,.0f} TL<br>İlan TL/m²: {r.unit_tl_m2:,.0f}<br><b>Tahmin TL/m²: {r.pred:,.0f}</b><br>"
                                                   f"Sınıf: {r.vclass}", max_width=260)).add_to(fg)
        fg.add_to(m); folium.LayerControl().add_to(m)
        out = st_folium(m, height=620, use_container_width=True, returned_objects=["last_clicked"])
    if out and out.get("last_clicked"):
        lat, lon = out["last_clicked"]["lat"], out["last_clicked"]["lng"]
        if E.boundary().union_all().contains(Point(lon, lat)):
            p, F = E.predict_points(model, meta, lon, lat)
            st.success(f"📍 {lat:.5f}, {lon:.5f} → **Tahmini değer: {p[0]:,.0f} TL/m²**  (endeks {p[0] / G.pred_tl_m2.median() * 100:.0f})")
            st.dataframe(F.T.rename(columns={0: "değer"}), use_container_width=True)
        else:
            st.info("Tıklanan nokta Silivri ilçe sınırı dışında.")

# ---------------- 2. fair price ----------------
with tabs[1]:
    st.subheader("Alıcılar için adil fiyat kontrolü")
    mode = st.radio("Giriş", ["Mevcut ilanı seç", "Yeni bilgi gir"], horizontal=True)
    if mode == "Mevcut ilanı seç":
        sel = st.selectbox("İlan", df.ilan_no)
        r = df[df.ilan_no == sel].iloc[0]
        lat, lon, m2, imar, tapu, price = r.latitude, r.longitude, r.m2, r.imar_durumu, r.tapu_durumu, r.fiyat_tl
    else:
        c = st.columns(3)
        lat = c[0].number_input("Enlem", value=41.12, format="%.6f"); lon = c[1].number_input("Boylam", value=28.25, format="%.6f")
        m2 = c[2].number_input("Alan (m²)", value=500.0, min_value=1.0)
        imar = c[0].selectbox("İmar durumu", ["Tarla", "Konut", "Villa", "Bağ & Bahçe", "Arazi"])
        tapu = c[1].selectbox("Tapu", ["Müstakil Tapulu", "Hisseli Tapu", "Kooperatif Hisseli Tapu"])
        price = c[2].number_input("İstenen fiyat (TL)", value=1_500_000.0, step=50_000.0)
    if st.button("Kontrol et", type="primary"):
        if not E.boundary().union_all().contains(Point(lon, lat)):
            st.error("Konum Silivri ilçe sınırı dışında.")
        else:
            p = E.predict_points(model, meta, lon, lat, m2, imar, tapu)[0][0]
            fair = p * m2; ratio = price / fair
            cls = value_class(ratio)
            c = st.columns(3)
            c[0].metric("Tahmini değer", f"{fair:,.0f} TL", f"{p:,.0f} TL/m²")
            c[1].metric("İstenen fiyat", f"{price:,.0f} TL", f"{price / m2:,.0f} TL/m²")
            c[2].metric("Fark", f"{(ratio - 1) * 100:+.0f} %", cls, delta_color="off")
            {"Fırsat (düşük fiyat)": st.success, "Makul": st.info, "Pahalı": st.error}[cls](
                f"Sonuç: **{cls}** (±{C.FAIR_BAND * 100:.0f}% bandı). Model hatası (RMSE) ≈ {meta['rmse_tl_m2']:,.0f} TL/m²; sonuç yol göstericidir.")

# ---------------- 3. search ----------------
with tabs[2]:
    st.subheader("Bütçe, alan ve imar durumuna göre en iyi fırsatlar")
    c = st.columns(3)
    budget = c[0].slider("Bütçe (TL)", 0, int(df.fiyat_tl.max()), (0, 5_000_000), step=100_000)
    area = c[1].slider("Alan (m²)", 0, int(df.m2.quantile(.99)), (0, 5000), step=50)
    im = c[2].multiselect("İmar", sorted(df.imar_group.dropna().unique()), default=sorted(df.imar_group.dropna().unique()))
    res = df[df.fiyat_tl.between(*budget) & df.m2.between(*area) & df.imar_group.isin(im)].sort_values("ratio")
    st.write(f"{len(res)} ilan bulundu (en iyi değer önce: ilan fiyatı / tahmin oranı küçük olan).")
    show = res[["ilan_no", "imar_durumu", "tapu_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred", "ratio", "class"]].rename(
        columns={"unit_tl_m2": "ilan TL/m²", "pred": "tahmin TL/m²", "ratio": "fiyat/tahmin"})
    st.dataframe(show.round(2), use_container_width=True, height=300)
    m = base_map(st.checkbox("Altlık harita", True, key="bm3"))
    for i, r in enumerate(res.head(10).itertuples()):
        folium.Marker([r.latitude, r.longitude], tooltip=f"#{i + 1} {r.ilan_no}: {r.fiyat_tl:,.0f} TL, oran {r.ratio:.2f}",
                      icon=folium.Icon(color="green", icon="star")).add_to(m)
    st_folium(m, height=450, use_container_width=True, returned_objects=[], key="m3")

# ---------------- 4. scenario ----------------
with tabs[3]:
    st.subheader("Senaryo analizi")
    st.write("Bir konuma yeni bir **metro/tren istasyonu, park, okul veya hastane** ekleyin ya da bir parselin **imar durumunu** değiştirin; tahmindeki değişimi görün.")
    kind = st.selectbox("Senaryo", ["Yeni raylı sistem istasyonu", "Yeni park", "Yeni okul", "Yeni hastane", "İmar değişikliği (tarla → konut)"])
    c = st.columns(2)
    slat = c[0].number_input("Enlem", value=41.15, format="%.6f", key="slat"); slon = c[1].number_input("Boylam", value=28.20, format="%.6f", key="slon")
    radius = st.slider("Etki gösterilecek yarıçap (km)", 1, 10, 4)
    if st.button("Senaryoyu çalıştır", type="primary"):
        pt = gpd.GeoDataFrame({"kind": ["station"]}, geometry=[Point(slon, slat)], crs="EPSG:4326")
        layer = {"Yeni raylı sistem istasyonu": "dist_rail_station", "Yeni park": "dist_park", "Yeni okul": "dist_school", "Yeni hastane": "dist_hospital"}.get(kind)
        near = G[(np.hypot((G.lon - slon) * 84, (G.lat - slat) * 111) <= radius)].copy()
        if layer:
            before = E.predict_points(model, meta, near.lon.values, near.lat.values)[0]
            after = E.predict_points(model, meta, near.lon.values, near.lat.values, extra_layers={layer: pt})[0]
        else:
            before = E.predict_points(model, meta, near.lon.values, near.lat.values, imar="Tarla")[0]
            after = E.predict_points(model, meta, near.lon.values, near.lat.values, imar="Konut")[0]
        near["change_pct"] = (after / before - 1) * 100
        c = st.columns(3)
        c[0].metric("Ortalama değişim", f"{near.change_pct.mean():+.1f} %")
        c[1].metric("En yüksek artış", f"{near.change_pct.max():+.1f} %")
        c[2].metric("Etkilenen hücre", f"{(near.change_pct.abs() > 0.5).sum()} / {len(near)}")
        m = base_map(True, 12)
        HeatMap(near[near.change_pct > 0][["lat", "lon", "change_pct"]].values.tolist(), radius=12, name="Değer artışı").add_to(m)
        folium.Marker([slat, slon], tooltip=kind, icon=folium.Icon(color="red")).add_to(m)
        st_folium(m, height=450, use_container_width=True, returned_objects=[], key="m4")

# ---------------- 5. upload & retrain ----------------
with tabs[4]:
    st.subheader("Yeni veri yükle ve modeli güncelle")
    st.download_button("📄 İlan şablonu (CSV)", E.template_csv(), "listing_template.csv", "text/csv")
    st.caption("Zorunlu sütunlar: " + ", ".join(E.REQUIRED) + ". GeoJSON için Point geometrisi + aynı öznitelikler (lat/lon gerekmez). Koordinatlar WGS84.")
    up = st.file_uploader("Yeni ilanlar (CSV veya GeoJSON)", type=["csv", "geojson", "json"])
    if up is not None:
        try:
            new, errs = E.validate_listings(E.read_upload(up, up.name))
        except Exception as e:
            new, errs = None, [f"Dosya okunamadı: {e}"]
        if errs:
            for e in errs: st.error(e)
        else:
            st.success(f"{len(new)} ilan doğrulandı."); st.dataframe(new.head(), use_container_width=True)
            if st.button("Modeli yeniden eğit ve haritaları güncelle", type="primary"):
                with st.spinner("Özellikler yerel katmanlardan hesaplanıyor ve model eğitiliyor..."):
                    old = dict(meta)
                    tbl = E.build_training_table(new)
                    _, newmeta = E.retrain(tbl, meta)
                st.cache_data.clear(); st.cache_resource.clear()
                comp = pd.DataFrame([{"sürüm": old["version"], "tarih": old["trained_at"], "n": old["n_train"], "R² (log)": old["r2_log"], "RMSE TL/m²": old["rmse_tl_m2"]},
                                     {"sürüm": newmeta["version"], "tarih": newmeta["trained_at"], "n": newmeta["n_train"], "R² (log)": newmeta["r2_log"], "RMSE TL/m²": newmeta["rmse_tl_m2"]}],
                                    index=["Önce", "Sonra"])
                st.table(comp.round(3)); st.info("Harita, endeks ve tahminler yeni modelle güncellendi. Sayfayı yenileyin.")
    st.divider()
    st.markdown("**Özellik katmanı ekle** (ör. yeni okul / park / istasyon noktaları, GeoJSON)")
    lay = st.selectbox("Katman", ["schools", "hospitals", "parks", "transit", "main_roads"])
    upl = st.file_uploader("Katman dosyası (GeoJSON)", type=["geojson", "json"], key="lay")
    if upl is not None:
        g, errs = E.validate_layer(upl, upl.name)
        if errs:
            for e in errs: st.error(e)
        elif st.button("Katmana ekle"):
            p = E.DATA / "osm" / f"{lay}.geojson"; old = gpd.read_file(p)
            g["kind"] = g.get("kind", "station" if lay == "transit" else lay)
            gpd.GeoDataFrame(pd.concat([old, g[[c for c in old.columns if c in g.columns]]], ignore_index=True), crs="EPSG:4326").to_file(p, driver="GeoJSON")
            E.fl._L = None; st.success(f"{len(g)} obje '{lay}' katmanına eklendi. Yeni tahminlerde kullanılacak.")

# ---------------- 6. download ----------------
with tabs[5]:
    st.subheader("Değerleme sonuçlarını indir")
    st.download_button("İlanlar + tahminler (CSV)", df[["ilan_no", "latitude", "longitude", "imar_durumu", "tapu_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred", "ratio", "class"]].to_csv(index=False).encode("utf-8"), "listings_valuation.csv")
    st.download_button("Grid tahmini ve fiyat endeksi (CSV)", G.round(5).to_csv(index=False).encode("utf-8"), "land_value_grid.csv")
    gj = gpd.GeoDataFrame(G, geometry=gpd.points_from_xy(G.lon, G.lat), crs="EPSG:4326").to_json()
    st.download_button("Grid tahmini (GeoJSON)", gj.encode("utf-8"), "land_value_grid.geojson")
    tif = E.OUT / "land_value_100m.tif"
    if tif.exists():
        st.download_button("Değer haritası (GeoTIFF)", tif.read_bytes(), tif.name)

# ---------------- 7. model ----------------
with tabs[6]:
    st.subheader("Model bilgisi")
    st.json({k: meta[k] for k in ["model", "version", "trained_at", "n_train", "r2_log", "r2_tl", "rmse_tl_m2", "cv"]})
    p = E.OUT / "model_comparison.csv"
    if p.exists(): st.dataframe(pd.read_csv(p), use_container_width=True)
    for img in ["shap_bar.png", "shap_summary.png", "obs_vs_pred.png", "lisa_map.png"]:
        if (E.OUT / img).exists(): st.image(str(E.OUT / img), width=650)
    st.caption("Veri kaynakları: sahibinden.com ilanları (Kasım 2026, elle toplandı), OpenStreetMap (© katkıcılar, ODbL), Sentinel-2, VIIRS, SRTM, ESA WorldCover, GHSL (GEE üzerinden önceden dışa aktarıldı).")
