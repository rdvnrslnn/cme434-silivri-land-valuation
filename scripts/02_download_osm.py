"""Download OSM layers for Silivri via Overpass and save them as GeoJSON (stored in the backend)."""
import json, sys, time
from pathlib import Path
import requests
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon, MultiPolygon
from shapely.ops import unary_union, polygonize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "osm"; OUT.mkdir(parents=True, exist_ok=True)
SERVERS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter"]
AREA = ""
BBOX = "40.98,27.93,41.42,28.47"  # Silivri district extent (S,W,N,E)

def overpass(body):
    q = f"[out:json][timeout:300];{body.replace('(BB)', '(' + BBOX + ')')}"
    for attempt in range(6):
        for url in SERVERS:
            try:
                r = requests.post(url, data={"data": q}, timeout=330)
                if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                    return r.json()["elements"]
                print("  ", url, r.status_code)
            except requests.RequestException as e:
                print("  ", url, type(e).__name__)
        time.sleep(10 * 2 ** attempt)
    raise RuntimeError("Overpass unavailable")

def to_geom(el):
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if "center" in el:
        return Point(el["center"]["lon"], el["center"]["lat"])
    if el["type"] == "way" and "geometry" in el:
        c = [(p["lon"], p["lat"]) for p in el["geometry"]]
        return Polygon(c) if len(c) > 3 and c[0] == c[-1] and el.get("tags", {}).get("highway") is None and el.get("tags", {}).get("natural") != "coastline" else LineString(c)
    if el["type"] == "relation" and "members" in el:
        lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in el["members"] if m.get("geometry")]
        polys = list(polygonize(unary_union(lines)))
        return unary_union(polys) if polys else unary_union(lines)
    return None

def save(name, body):
    els = overpass(body)
    rows = [{"osm_id": e["id"], "name": e.get("tags", {}).get("name"), "kind": next((e.get("tags", {}).get(k) for k in ("highway", "amenity", "leisure", "railway", "public_transport", "natural", "waterway", "place", "boundary") if e.get("tags", {}).get(k)), None), "geometry": to_geom(e)} for e in els]
    gdf = gpd.GeoDataFrame([r for r in rows if r["geometry"] is not None], crs="EPSG:4326")
    gdf.to_file(OUT / f"{name}.geojson", driver="GeoJSON")
    print(f"{name}: {len(gdf)}")

LAYERS = {
    "boundary": 'rel["name"="Silivri"]["admin_level"="6"](BB);out geom;',
    "main_roads": 'way["highway"~"^(motorway|trunk|primary|secondary)(_link)?$"](BB);out geom;',
    "all_roads": 'way["highway"~"^(tertiary|unclassified|residential)$"](BB);out geom;',
    "schools": '(node["amenity"~"^(school|kindergarten|university|college)$"](BB);way["amenity"~"^(school|kindergarten|university|college)$"](BB););out center;',
    "hospitals": '(node["amenity"~"^(hospital|clinic|doctors)$"](BB);way["amenity"~"^(hospital|clinic)$"](BB););out center;',
    "parks": '(way["leisure"~"^(park|garden|playground)$"](BB);node["leisure"="park"](BB););out center;',
    "transit": '(node["highway"="bus_stop"](BB);node["railway"~"^(station|halt)$"](BB);node["public_transport"="station"](BB););out;',
    "coastline": 'way["natural"="coastline"](BB);out geom;',
    "rivers": '(way["waterway"~"^(river|stream)$"](BB);way["natural"="water"](BB););out geom;',
    "places": 'node["place"~"^(town|village|suburb|neighbourhood)$"](BB);out;',
}

for n, b in LAYERS.items():
    if len(sys.argv) > 1 and n not in sys.argv[1:]:
        continue
    save(n, b)
