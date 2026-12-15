[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25233912.svg)](https://doi.org/10.5281/zenodo.25233912)

# A GIS and ML-Based Land Parcel Valuation System for Decision Support – Silivri, İstanbul

**Course:** CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

**Group members**

| Name | Student number |
|---|---|
| Başar Can Kılıç | 2310213256 |
| Rıdvan Arslan | 2210213047 |
| Ozan Aydoğan | 2210213271 |

**Hosted system:** https://silivri-arsa-degerleme.streamlit.app
**Zenodo DOI:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25233912.svg)](https://doi.org/10.5281/zenodo.25233912)

> The results of this system are guidance only and are **not** an official appraisal by a licensed valuation expert.

---

## Overview
The system estimates the unit land value (TL/m²) of land parcels (arsa / tarla) in **Silivri district, İstanbul**.
337 "Satılık Arsa" listings were collected manually between **01.11.2026 and 01.12.2026**; each listing's parcel centroid
was read from the listing map. Ad details, OpenStreetMap accessibility features and Google Earth Engine remote-sensing
features (30 features in total) are joined to build a spatial regression dataset. Random Forest, XGBoost and LightGBM
are tuned and compared with **spatial block cross-validation** (5 folds, 3 km blocks); the best model is explained with
SHAP and used to map land value and a land-price index (study-area median = 100) on a 100 m grid.
A Streamlit + Folium web GIS application lets buyers, appraisers, municipalities and planners use the results.

## Results (spatial block CV)
| Model | R² (log TL/m²) | R² (TL/m²) | RMSE (TL/m²) |
|---|---|---|---|
| **XGBoost** (best) | 0.508 | 0.417 | 1,629 |
| Random Forest | 0.494 | 0.412 | 1,636 |
| LightGBM | 0.483 | 0.426 | 1,616 |

Global Moran's I of log unit price = 0.147 (p = 0.001, KNN k = 8) → significant spatial clustering (see `outputs/lisa_map.png`).

## Repository structure
```
app/            Streamlit web GIS application (app.py, engine.py, config.py)
scripts/        Processing pipeline (01–07) and the local feature engine (features_local.py)
gee/            Google Earth Engine script (feature extraction + raster export)
data/           value_points (CSV/GeoJSON/GPKG/SHP), regression_dataset.csv, data_dictionary.md
data/osm/       OpenStreetMap layers stored in the backend (GeoJSON)
data/rasters/   GEE rasters stored in the backend (GeoTIFF, EPSG:32635)
models/         Trained model (joblib) + metadata (version, metrics)
outputs/        Model comparison, tuning results, SHAP, LISA, land-value raster/grid
```

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1 | `scripts/01_build_value_points.py` | value_points.csv/.geojson/.gpkg/.shp (needs the private listing table) |
| 2 | `scripts/02_download_osm.py` | data/osm/*.geojson (Overpass API, 15.12.2026) |
| – | `gee/gee_features.js` (run in GEE Code Editor) | gee_features.csv + rasters (Sentinel-2 image date 2026-07-20) |
| 3 | `scripts/03_spatial_autocorrelation.py` | Moran's I, LISA map |
| 4 | `scripts/04_osm_features.py` | osm_features.csv |
| 5 | `scripts/05_build_dataset.py` | regression_dataset.csv, value_points.gpkg |
| 6 | `scripts/06_train_models.py` | model comparison, tuning, SHAP, best model |
| 7 | `scripts/07_predict_grid.py 100` | land_value_100m.tif, grid + price index |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
The backend is standalone: all feature layers (OSM vectors, GEE rasters) and the model are stored in this repository,
so features are computed locally for any location. No GEE / Google Maps / Overpass call is made while the app runs.
The online basemap is optional and can be switched off.

## App features
Click-to-value map · listing details · fair-price check (±15 %) · search by budget/area/imar · filters by imar and value
class · scenarios (new rail station, park, school, hospital, re-zoning) · land-price index map · upload new listings or
feature layers (CSV/GeoJSON, template, validation) · retraining with model version, date and before/after accuracy ·
download results (CSV, GeoJSON, GeoTIFF).

## Data and privacy
Listings were collected manually from publicly visible ads (no scraping, no seller names or phone numbers).
Following the course rules, listing URLs and İlan No are **not** published: the `ilan_no` column in this repository holds
anonymous IDs (P001…P337); the original IDs and URLs are in the private report appendix.
OpenStreetMap data © OpenStreetMap contributors (ODbL).

## Citation
Kılıç, B. C., Arslan, R., & Aydoğan, O. (2026). *A GIS and ML-Based Land Parcel Valuation System for Decision Support – Silivri, İstanbul* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25233912
