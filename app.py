"""
app.py — versi bersih, khusus untuk voxel_fiscal_cadastre.html

Hanya berisi:
  - GET /                    -> serve halaman utama
  - GET /get_building_data   -> geometri 6.757 building dari Building.geojson
  - GET /get_gabungan_data   -> 409 titik sampel survei dari DATA_GABUNGAN.geojson

Dependency yang dibutuhkan (lihat requirements.txt): flask, geopandas, numpy.
Tidak lagi membutuhkan gdal/ogr/shapely manual, src.voxelization, atau
src.polyhedral_surface — semua itu hanya dipakai oleh voxel.html /
voxel_analysis.html yang tidak ikut dalam paket ini.
"""

from flask import Flask, render_template, jsonify
from dotenv import load_dotenv
import geopandas as gpd
import numpy as np
import os
import json
import logging

# ------------------------------------------------------------------
# Load .env (berisi MAPBOX_TOKEN) — file ini TIDAK boleh ikut di-commit
# ------------------------------------------------------------------
load_dotenv()

# ------------------------------------------------------------------
# Setup logging
# ------------------------------------------------------------------
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    filename='logs/app.log',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

app = Flask(__name__)

# ------------------------------------------------------------------
# Path data — sesuaikan kalau struktur foldermu berbeda
# ------------------------------------------------------------------
BUILDING_GEOJSON_PATH = os.path.join('data', 'Building.geojson')
GABUNGAN_GEOJSON_PATH = 'DATA_GABUNGAN.geojson'

MAPBOX_TOKEN = os.environ.get('MAPBOX_TOKEN', '')
if not MAPBOX_TOKEN:
    logging.warning("MAPBOX_TOKEN tidak ditemukan di environment variable — peta tidak akan tampil. Set di file .env")


# ------------------------------------------------------------------
# Helper: bersihkan NaN/Inf supaya aman di-JSON-kan
# ------------------------------------------------------------------
def clean_data_for_json(data):
    if isinstance(data, dict):
        return {k: clean_data_for_json(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [clean_data_for_json(item) for item in data]
    elif isinstance(data, (np.floating, float)) and (np.isnan(data) or np.isinf(data)):
        return None
    elif isinstance(data, np.integer):
        return int(data)
    elif isinstance(data, np.floating):
        return float(data)
    return data


# ------------------------------------------------------------------
# Route: halaman utama
# ------------------------------------------------------------------
@app.route('/')
def index():
    return render_template('voxel_fiscal_cadastre.html', mapbox_token=MAPBOX_TOKEN)


# ------------------------------------------------------------------
# Route: geometri building (untuk peta + voxelisasi 3D on-click)
# ------------------------------------------------------------------
@app.route('/get_building_data')
def get_building_data():
    logging.info(f"Fetching data from {BUILDING_GEOJSON_PATH}")
    try:
        if not os.path.exists(BUILDING_GEOJSON_PATH):
            logging.error(f"File not found: {BUILDING_GEOJSON_PATH}")
            return jsonify({"error": "File Building.geojson tidak ditemukan"}), 404

        gdf = gpd.read_file(BUILDING_GEOJSON_PATH)

        if gdf.crs != "EPSG:4326":
            logging.info(f"Converting CRS from {gdf.crs} to EPSG:4326")
            gdf = gdf.to_crs("EPSG:4326")

        gdf['geometry'] = gdf.geometry.apply(
            lambda geom: geom.buffer(0) if geom is not None and not geom.is_valid else geom
        )
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]

        if gdf.empty:
            logging.warning("No valid geometries in Building.geojson")
            return jsonify({"error": "Tidak ada data geometri yang valid di Building.geojson"}), 404

        geojson_data = json.loads(gdf.to_json())
        cleaned_data = clean_data_for_json(geojson_data)

        logging.info(f"Successfully loaded {len(gdf)} features from Building.geojson")
        return jsonify(cleaned_data)

    except Exception as e:
        logging.error(f"Error in get_building_data: {e}")
        return jsonify({"error": str(e)}), 500


# ------------------------------------------------------------------
# Route: titik sampel survei (409 titik, untuk nearest-neighbor join
# atribut lingkungan/risiko yang tidak ada di Building.geojson)
# ------------------------------------------------------------------
@app.route('/get_gabungan_data')
def get_gabungan_data():
    logging.info(f"Fetching data from {GABUNGAN_GEOJSON_PATH}")
    try:
        if not os.path.exists(GABUNGAN_GEOJSON_PATH):
            logging.error(f"File not found: {GABUNGAN_GEOJSON_PATH}")
            return jsonify({"error": "File DATA_GABUNGAN.geojson tidak ditemukan"}), 404

        with open(GABUNGAN_GEOJSON_PATH, 'r', encoding='utf-8') as f:
            geojson = json.load(f)

        def clean_str(v):
            if v is None:
                return None
            return str(v).strip()

        def yn(v):
            v = clean_str(v)
            if v is None:
                return None
            v_up = v.upper()
            if v_up in ('Y', 'YA'):
                return 1
            if v_up in ('T', 'TIDAK'):
                return 0
            return None

        epidemi_map = {'TINGGI': 2, 'SEDANG': 1}
        pencahayaan_map = {'TERBIT': 2, 'TENGGELAM': 1, 'TENGGALAM': 1, 'TIDAK': 0}

        cleaned_features = []
        for feat in geojson.get('features', []):
            props = feat.get('properties', {})
            geom = feat.get('geometry')
            if not geom:
                continue

            potensi_sumberdaya = clean_str(props.get('Potensi Sumberdaya (Air, Mineral) Bawah Tanah'))
            kondisi_rumah = clean_str(props.get('Kondisi rumah'))
            pencahayaan_raw = clean_str(props.get('Pencahayaan'))
            epidemi_raw = clean_str(
                props.get('Epidemi (Wabah) covid-19 ') or props.get('Epidemi (Wabah) covid-19')
            )
            banjir_raw = clean_str(props.get('BANJIR'))

            encoded = {
                'fid': props.get('FID'),
                'nib': props.get('NIB'),
                'potensi_sumberdaya': 1 if potensi_sumberdaya == 'Ada' else (0 if potensi_sumberdaya == 'Tidak Ada' else None),
                'kedekatan_jalan': yn(props.get('Kedekatan dengan jalan utama (Y/T)')),
                'epidemi': epidemi_map.get(epidemi_raw.upper()) if epidemi_raw else None,
                'banjir': 1 if banjir_raw == 'Sedang' else (0 if banjir_raw == 'Tidak Ada' else None),
                'kondisi_rumah': 1 if kondisi_rumah and kondisi_rumah.upper() == 'BARU' else (0 if kondisi_rumah and kondisi_rumah.upper() == 'LAMA' else None),
                'ruang_bawah_tanah': yn(props.get('Keberadaan ruang bawah tanah')),
                'teras': yn(props.get('Keberadaan teras')),
                'pencahayaan': pencahayaan_map.get(pencahayaan_raw.upper()) if pencahayaan_raw else None,
                'green_view': yn(props.get('Green View')),
            }

            cleaned_features.append({
                'type': 'Feature',
                'properties': encoded,
                'geometry': geom
            })

        result = {'type': 'FeatureCollection', 'features': cleaned_features}
        logging.info(f"Successfully loaded & cleaned {len(cleaned_features)} features from DATA_GABUNGAN.geojson")
        return jsonify(result)

    except Exception as e:
        logging.error(f"Error in get_gabungan_data: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)