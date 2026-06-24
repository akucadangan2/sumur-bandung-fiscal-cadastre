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
from pyproj import Transformer
from shapely.geometry import shape, mapping
import numpy as np
import os
import json
import logging

# ------------------------------------------------------------------
# Load .env (berisi MAPBOX_TOKEN) — file ini TIDAK boleh ikut di-commit
# ------------------------------------------------------------------
load_dotenv()

# ------------------------------------------------------------------
# Setup logging (fallback ke console-only kalau folder logs/ tidak bisa dibuat,
# misal di platform PaaS dengan filesystem terbatas)
# ------------------------------------------------------------------
try:
    os.makedirs('logs', exist_ok=True)
    logging.basicConfig(
        filename='logs/app.log',
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
except OSError:
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.warning("Tidak bisa membuat folder logs/, fallback ke console logging")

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

        with open(BUILDING_GEOJSON_PATH, 'r', encoding='utf-8') as f:
            geojson = json.load(f)

        # Building.geojson sumber aslinya CRS EPSG:32748 (UTM 48S) -- transform ke EPSG:4326 (lat/lon)
        source_crs = geojson.get('crs', {}).get('properties', {}).get('name', '')
        needs_transform = '32748' in source_crs or 'EPSG::32748' in source_crs

        transformer = None
        if needs_transform:
            transformer = Transformer.from_crs("EPSG:32748", "EPSG:4326", always_xy=True)
            logging.info("Transforming geometry from EPSG:32748 to EPSG:4326")

        def transform_coords(coords):
            """Rekursif transform koordinat (handle Polygon/MultiPolygon nested list)."""
            if not coords:
                return coords
            if isinstance(coords[0], (int, float)):
                x, y = coords[0], coords[1]
                lon, lat = transformer.transform(x, y)
                return [lon, lat]
            return [transform_coords(c) for c in coords]

        cleaned_features = []
        for feat in geojson.get('features', []):
            geom_dict = feat.get('geometry')
            if not geom_dict:
                continue
            try:
                if transformer:
                    geom_dict = dict(geom_dict)
                    geom_dict['coordinates'] = transform_coords(geom_dict['coordinates'])

                geom = shape(geom_dict)
                if not geom.is_valid:
                    geom = geom.buffer(0)
                if geom.is_empty:
                    continue

                cleaned_features.append({
                    'type': 'Feature',
                    'properties': feat.get('properties', {}),
                    'geometry': mapping(geom)
                })
            except Exception as geom_err:
                logging.warning(f"Skipping invalid geometry: {geom_err}")
                continue

        if not cleaned_features:
            logging.warning("No valid geometries in Building.geojson")
            return jsonify({"error": "Tidak ada data geometri yang valid di Building.geojson"}), 404

        result = {'type': 'FeatureCollection', 'features': cleaned_features}
        cleaned_data = clean_data_for_json(result)

        logging.info(f"Successfully loaded {len(cleaned_features)} features from Building.geojson")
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
    # PORT disediakan otomatis oleh Render lewat environment variable.
    # Untuk lokal, default ke 5000 kalau PORT tidak diset.
    port = int(os.environ.get('PORT', 5000))
    debug_mode = os.environ.get('FLASK_DEBUG', 'true').lower() == 'true'
    app.run(debug=debug_mode, host='0.0.0.0', port=port)