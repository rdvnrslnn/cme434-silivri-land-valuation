# Data dictionary – regression_dataset.csv / value_points.gpkg

| Column | Unit | Description | Source / date / resolution |
|---|---|---|---|
| ilan_no | – | Listing ID (kept private; not published on GitHub) | sahibinden.com, 01.11–01.12.2026 |
| ilan_tarihi | date | Listing date | sahibinden.com |
| latitude, longitude | ° (WGS84) | Parcel centroid read from the listing map | sahibinden.com map, manual |
| x, y | m | Projected coordinates, UTM 35N (EPSG:32635) | derived |
| imar_durumu | category | Zoning status (Tarla, Konut, Villa, Bağ & Bahçe, …) | listing |
| m2 | m² | Parcel (share) area | listing |
| fiyat_tl | TL | Asking price | listing |
| emsal | ratio | KAKS/Emsal (filled for 3 listings only; not applicable to most tarla) | listing |
| gabari | m | Not given in listings (mostly agricultural land) – not used | listing |
| tapu_durumu | category | Title deed status | listing |
| kimden | category | Not recorded – not used | listing |
| **unit_tl_m2** | TL/m² | **Label** = fiyat_tl / m2 | derived |
| log_m2 | ln(m²) | Log parcel area | derived |
| imarli | 0/1 | Zoned for building (Konut/Villa) | derived |
| tapu_mustakil, tapu_hisseli | 0/1 | Deed dummies | derived |
| imar_tarla, imar_konut, imar_villa, imar_bag_bahce | 0/1 | Zoning dummies | derived |
| dist_motorway | m | Distance to motorway/trunk | OpenStreetMap, Overpass, 15.12.2026, vector |
| dist_main_road | m | Distance to motorway/trunk/primary/secondary | OSM, 15.12.2026 |
| dist_local_road | m | Distance to tertiary/unclassified/residential road | OSM, 15.12.2026 |
| dist_school | m | Distance to nearest school/kindergarten/university | OSM, 15.12.2026 |
| n_school_2km | count | Schools within 2 km | OSM |
| dist_hospital | m | Distance to hospital/clinic/doctor | OSM |
| dist_park | m | Distance to park/garden/playground | OSM |
| dist_bus_stop | m | Distance to bus stop | OSM |
| dist_rail_station | m | Distance to rail station/halt | OSM |
| dist_coast | m | Distance to Marmara coastline | OSM |
| dist_water | m | Distance to river / water body | OSM |
| dist_village | m | Distance to nearest village/neighbourhood centre | OSM |
| dist_city_centre | m | Distance to Silivri town centre (41.0739 N, 28.2464 E) | derived |
| ndvi, ndbi, mndwi | index | Mean in 100 m buffer, Sentinel-2 SR median Jun–Nov 2026 | GEE COPERNICUS/S2_SR_HARMONIZED, 10–20 m |
| ntl | nW/cm²/sr | VIIRS night lights, mean 2025–2026 | GEE NOAA/VIIRS/DNB/MONTHLY_V1, ~460 m |
| elevation, slope | m, ° | SRTM DEM | GEE USGS/SRTMGL1_003, 30 m |
| built_share, tree_share, crop_share | 0–1 | Share of class within 300 m | GEE ESA/WorldCover/v200 (2021), 10 m |
| landcover | class | WorldCover class at point (mode, 100 m) | ESA WorldCover, 10 m |
| built_change | m² | Built-up surface change 2010→2020 | GEE JRC/GHSL/P2023A/GHS_BUILT_S, 100 m |
