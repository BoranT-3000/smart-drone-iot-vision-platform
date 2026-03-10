import cv2
import time
import threading
import sqlite3
import requests
import socket
import json
import base64
import os
import re
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
from queue import Queue
from flask import Flask, render_template, jsonify, request, session
from flask_socketio import SocketIO, emit
from flask_session import Session
import paho.mqtt.client as mqtt
from groq import Groq
import subprocess

import PyPDF2
from io import BytesIO

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
DB_PATH = os.environ.get("SMART_DASHBOARD_DB_PATH", str(BASE_DIR / "smart_dashboard.db"))
DEFAULT_MQTT_BROKER = os.environ.get("MQTT_BROKER", "localhost").strip() or "localhost"

# ============ FAISS & TEXT PROCESSING ============
import faiss
import numpy as np
import pickle
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
try:
    from duckduckgo_search import DDGS
    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

try:
    from youtube_transcript_api import YouTubeTranscriptApi
    YT_TRANSCRIPT_AVAILABLE = True
except ImportError:
    YT_TRANSCRIPT_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

# ============ GEMINI SETUP ============
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    print("⚠ google-generativeai paketi yüklü değil")
    GEMINI_AVAILABLE = False

# ============ FLASK SETUP ============
app = Flask(__name__)
app.config['SECRET_KEY'] = 'smart-dashboard-secret'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SESSION_TYPE'] = 'filesystem'
Session(app)
socketio = SocketIO(app, cors_allowed_origins="*")

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('faiss_db', exist_ok=True)

# ============ EMBEDDINGS SETUP ============
EMBED_DIM = 384  # Fallback, gerçek değer modelden alınacak
# Varsayılanı yerel klasöre çekildi; gerekirse HF_EMBED_MODEL env ile override edilebilir
EMBED_MODEL_NAME = os.environ.get('HF_EMBED_MODEL', 'models/hf/paraphrase-multilingual-MiniLM-L12-v2')
print(f"🔄 Embeddings modeli yükleniyor: {EMBED_MODEL_NAME}")
try:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME,
        model_kwargs={"trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True},
    )
    EMBED_DIM = len(embeddings.embed_query("test"))
    print("✓ Embeddings modeli yüklendi")
except Exception as e:
    print(f"✗ Embeddings hatası: {e}")
    print("⚠ Sistem devam edebilir ama FAISS çalışmayabilir")
    embeddings = None

# ============ FAISS SETUP ============
faiss_index = None
faiss_metadata = []
FAISS_INDEX_PATH = 'faiss_db/documents.index'
FAISS_METADATA_PATH = 'faiss_db/documents.pkl'

def load_faiss_index():
    global faiss_index, faiss_metadata
    dimension = EMBED_DIM if embeddings else 384
    faiss_metadata = []
    try:
        if os.path.exists(FAISS_METADATA_PATH):
            with open(FAISS_METADATA_PATH, 'rb') as f:
                faiss_metadata = pickle.load(f)
        if os.path.exists(FAISS_INDEX_PATH):
            faiss_index = faiss.read_index(FAISS_INDEX_PATH)
            print(f"✓ FAISS index yüklendi ({len(faiss_metadata)} chunk)")
            metric_type = getattr(faiss_index, 'metric_type', faiss.METRIC_INNER_PRODUCT)
            needs_reset = metric_type != faiss.METRIC_INNER_PRODUCT or faiss_index.d != dimension
            if needs_reset:
                print("⚠ Mevcut FAISS index L2 veya yanlış boyutta, yeniden oluşturulacak")
                faiss_index = faiss.IndexFlatIP(dimension)
                if embeddings and faiss_metadata:
                    for item in faiss_metadata:
                        embedding = embeddings.embed_query(item['content'])
                        vector = np.array([embedding], dtype='float32')
                        faiss.normalize_L2(vector)
                        faiss_index.add(vector)
                    print(f"✓ FAISS index metadata'dan yeniden oluşturuldu ({len(faiss_metadata)} chunk)")
                else:
                    faiss_index = faiss.IndexFlatIP(dimension)
                    faiss_metadata = []
                    print("⚠ Embeddings veya metadata yok, boş index oluşturuldu")
        else:
            faiss_index = faiss.IndexFlatIP(dimension)
            print("✓ Yeni FAISS index oluşturuldu")
    except Exception as e:
        print(f"✗ FAISS yükleme hatası: {e}")
        faiss_index = faiss.IndexFlatIP(dimension)
        faiss_metadata = []

def save_faiss_index():
    try:
        if faiss_index is not None:
            faiss.write_index(faiss_index, FAISS_INDEX_PATH)
            with open(FAISS_METADATA_PATH, 'wb') as f:
                pickle.dump(faiss_metadata, f)
            print(f"✓ FAISS index kaydedildi ({len(faiss_metadata)} chunk)")
    except Exception as e:
        print(f"✗ FAISS kaydetme hatası: {e}")

load_faiss_index()

# ============ TEXT SPLITTER ============
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""]
)

def ingest_text_content(content, filename="web_import.txt", model_name="default"):
    """Metni veritabanına kaydedip FAISS'a indeksler."""
    global faiss_index, faiss_metadata

    content = (content or "").strip()
    if not content:
        return {'added': 0, 'doc_id': None}

    timestamp = datetime.now().isoformat()

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO documents (timestamp, filename, content, model_name) VALUES (?, ?, ?, ?)',
              (timestamp, filename, content, model_name))
    doc_id = c.lastrowid
    conn.commit()
    conn.close()

    chunks = text_splitter.split_text(content)
    if not chunks:
        chunks = [content]

    added = 0
    for i, chunk in enumerate(chunks):
        if not chunk.strip() or len(chunk.strip()) < 10:
            continue
        if embeddings:
            embedding = embeddings.embed_query(chunk)
            vector = np.array([embedding], dtype='float32')
            faiss.normalize_L2(vector)
            faiss_index.add(vector)
            faiss_metadata.append({
                'content': chunk,
                'metadata': {
                    'filename': filename,
                    'model_name': model_name,
                    'chunk_index': i,
                    'document_id': doc_id,
                    'timestamp': timestamp
                }
            })
            added += 1

    save_faiss_index()
    return {'added': added, 'doc_id': doc_id, 'chunks': len(chunks)}

# ============ APP STATE STORAGE ============
APP_STATE_DIR = BASE_DIR / "state"
APP_STATE_FILE = APP_STATE_DIR / "app_state.json"

LEGACY_API_KEYS_FILE = BASE_DIR / "api_keys.json"
LEGACY_ACTIVE_MODELS_FILE = BASE_DIR / "active_models.json"
LEGACY_CAMERA_SOURCE_FILE = BASE_DIR / "camera_source.json"

DEFAULT_APP_STATE = {
    "api_keys": {
        "groq": "",
        "gemini": "",
    },
    "active_models": [],
    "camera": {
        "source": 0,
    },
    "mqtt": {
        "broker": DEFAULT_MQTT_BROKER,
        "port": 1883,
        "topic": "sensor/data",
        "keepalive": 60,
    },
}

app_state_lock = threading.Lock()
app_state_cache = None


def _read_json_file(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def _normalize_camera_source(source):
    if isinstance(source, str) and source.strip().isdigit():
        return int(source.strip())
    return source if source is not None else 0


def _deep_merge_dict(base, override):
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _save_app_state_unlocked(state):
    APP_STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{APP_STATE_FILE}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, APP_STATE_FILE)


def _migrate_legacy_state(state):
    changed = False

    legacy_keys = _read_json_file(LEGACY_API_KEYS_FILE, default={})
    if isinstance(legacy_keys, dict):
        for provider in ("groq", "gemini"):
            if not state["api_keys"].get(provider) and legacy_keys.get(provider):
                state["api_keys"][provider] = legacy_keys.get(provider, "")
                changed = True

    legacy_models = _read_json_file(LEGACY_ACTIVE_MODELS_FILE, default=[])
    if isinstance(legacy_models, list) and not state.get("active_models"):
        state["active_models"] = [m for m in legacy_models if isinstance(m, str)]
        changed = True

    legacy_camera = _read_json_file(LEGACY_CAMERA_SOURCE_FILE, default={})
    if isinstance(legacy_camera, dict):
        source = legacy_camera.get("source")
        if source is not None and state["camera"].get("source", 0) == 0:
            state["camera"]["source"] = _normalize_camera_source(source)
            changed = True

    state["camera"]["source"] = _normalize_camera_source(state["camera"].get("source", 0))
    return changed


def _load_app_state_unlocked():
    disk_state = _read_json_file(APP_STATE_FILE, default={})
    state = _deep_merge_dict(DEFAULT_APP_STATE, disk_state if isinstance(disk_state, dict) else {})
    migrated = _migrate_legacy_state(state)
    if migrated or not APP_STATE_FILE.exists():
        _save_app_state_unlocked(state)
    return state


def _get_app_state():
    global app_state_cache
    with app_state_lock:
        if app_state_cache is None:
            app_state_cache = _load_app_state_unlocked()
        return app_state_cache


def _update_app_state(mutator):
    global app_state_cache
    with app_state_lock:
        if app_state_cache is None:
            app_state_cache = _load_app_state_unlocked()
        mutator(app_state_cache)
        _save_app_state_unlocked(app_state_cache)
        return app_state_cache


def get_mqtt_config():
    state = _get_app_state()
    cfg = state.get("mqtt", {})
    env_broker = os.environ.get("MQTT_BROKER", "").strip()
    broker = env_broker or str(cfg.get("broker", DEFAULT_MQTT_BROKER)).strip() or DEFAULT_MQTT_BROKER
    try:
        port = int(cfg.get("port", 1883) or 1883)
    except Exception:
        port = 1883
    try:
        keepalive = int(cfg.get("keepalive", 60) or 60)
    except Exception:
        keepalive = 60
    return {
        "broker": broker,
        "port": port,
        "topic": str(cfg.get("topic", "sensor/data")).strip() or "sensor/data",
        "keepalive": keepalive,
    }


def save_mqtt_config(broker, port, topic, keepalive=60):
    broker = str(broker).strip() or DEFAULT_MQTT_BROKER
    topic = str(topic).strip() or "sensor/data"
    port = int(port)
    keepalive = int(keepalive)

    def _mutate(state):
        state["mqtt"]["broker"] = broker
        state["mqtt"]["port"] = port
        state["mqtt"]["topic"] = topic
        state["mqtt"]["keepalive"] = keepalive

    _update_app_state(_mutate)


# ============ API KEY STORAGE ============
def load_api_keys():
    """API key'leri app_state dosyasından yükle"""
    global groq_api_key, gemini_api_key, groq_client, gemini_client

    try:
        keys = _get_app_state().get("api_keys", {})

        if keys.get("groq"):
            groq_api_key = keys["groq"]
            groq_client = Groq(api_key=groq_api_key)
            print(f"✓ Groq API key yüklendi: {groq_api_key[:10]}...")

        if keys.get("gemini") and GEMINI_AVAILABLE:
            gemini_api_key = keys["gemini"]
            genai.configure(api_key=gemini_api_key)
            print(f"✓ Gemini API key yüklendi: {gemini_api_key[:10]}...")
    except Exception as e:
        print(f"⚠ API key yükleme hatası: {e}")


def save_api_keys():
    """API key'leri app_state dosyasına kaydet"""
    try:
        def _mutate(state):
            state["api_keys"]["groq"] = groq_api_key or ""
            state["api_keys"]["gemini"] = gemini_api_key or ""

        _update_app_state(_mutate)
        print("✓ API key'ler app_state'e kaydedildi")
    except Exception as e:
        print(f"✗ API key kaydetme hatası: {e}")


def delete_api_key(provider):
    """Belirli bir provider'ın API key'ini sil"""
    global groq_api_key, groq_client, gemini_api_key, gemini_client

    try:
        if provider == "groq":
            groq_api_key = None
            groq_client = None
            print("✓ Groq API key silindi")
        elif provider == "gemini":
            gemini_api_key = None
            gemini_client = None
            print("✓ Gemini API key silindi")
        else:
            return False

        def _mutate(state):
            state["api_keys"][provider] = ""

        _update_app_state(_mutate)
        return True
    except Exception as e:
        print(f"✗ API key silme hatası: {e}")
        return False

# ============ GLOBAL VARIABLES ============
sensor_data = {
    'latest': {},
    'history': deque(maxlen=500),
    'timestamp': None
}
sensor_lock = threading.Lock()

groq_api_key = None
groq_client = None
groq_lock = threading.Lock()

gemini_api_key = None
gemini_client = None
gemini_lock = threading.Lock()

active_ai = {'provider': None, 'model': None}

available_models = {
    'yolov8n.pt': {
        'name': 'YOLOv8 Nano',
        'size': '3.2 MB',
        'speed': 'Çok Hızlı',
        'type': 'builtin',
        'model_type': 'detection'  # EKLENEN
    },
    'yolov8s.pt': {
        'name': 'YOLOv8 Small',
        'size': '11.2 MB',
        'speed': 'Hızlı',
        'type': 'builtin',
        'model_type': 'detection'  # EKLENEN
    },
    'yolov8m.pt': {
        'name': 'YOLOv8 Medium',
        'size': '22 MB',
        'speed': 'Dengeli',
        'type': 'builtin',
        'model_type': 'detection'  # EKLENEN
    },
}



active_models = {}
model_lock = threading.Lock()

def save_active_models():
    """Aktif modelleri app_state dosyasına kaydet"""
    try:
        model_list = list(active_models.keys())

        def _mutate(state):
            state["active_models"] = model_list

        _update_app_state(_mutate)
        print(f"✓ Aktif modeller app_state'e kaydedildi: {model_list}")
    except Exception as e:
        print(f"✗ Model kaydetme hatası: {e}")

def load_active_models():
    """App_state'ten kaydedilmiş modelleri yükle"""
    global active_models

    try:
        model_files = _get_app_state().get("active_models", [])

        for model_file in model_files:
            if model_file in available_models:
                try:
                    model_path = model_file if os.path.exists(model_file) else os.path.join('models', model_file)
                    if os.path.exists(model_path):
                        active_models[model_file] = YOLO(model_path)
                        print(f"✓ Model otomatik yüklendi: {model_file}")
                    else:
                        print(f"⚠ Model dosyası bulunamadı: {model_path}")
                except Exception as e:
                    print(f"✗ Model yükleme hatası ({model_file}): {e}")
    except Exception as e:
        print(f"✗ Model state yükleme hatası: {e}")

# ============ CAMERA & YOLO ============
camera = None
camera_lock = threading.Lock()
detection_results = []
camera_active = False
stream_fps = 0
detection_fps = 0
detection_executor = ThreadPoolExecutor(max_workers=4)
latest_frame_base64 = None
display_stop_event = threading.Event()
opencv_display_thread = None
frame_skip_mod = 0

# Camera Source (0 = webcam, RTSP URL = stream)
camera_source = _normalize_camera_source(_get_app_state().get("camera", {}).get("source", 0))
CAMERA_SKIP_FRAMES = 0  # 0 = her karede inference
CAMERA_INFER_SCALE = 0.6  # Inference için downscale (0.6 = %60 boyut; daha yüksek FPS)

# FPS Tracking (Thread örneğindeki gibi - basit ve doğru)
fps_counter = 0
fps_prev_time = time.time()
detection_counter = 0
detection_prev_time = time.time()

def load_camera_source():
    """App_state içinden kamera kaynağını yükle"""
    global camera_source
    try:
        source = _get_app_state().get("camera", {}).get("source", 0)
        camera_source = _normalize_camera_source(source)
        print(f"✓ Kamera kaynağı app_state'ten yüklendi: {camera_source}")
    except Exception as e:
        print(f"⚠ Kamera kaynağı yükleme hatası: {e}")

def save_camera_source():
    """Kamera kaynağını app_state'e kaydet"""
    try:
        source = _normalize_camera_source(camera_source)

        def _mutate(state):
            state["camera"]["source"] = source

        _update_app_state(_mutate)
        print(f"✓ Kamera kaynağı app_state'e kaydedildi: {source}")
    except Exception as e:
        print(f"✗ Kamera kaynağı kaydetme hatası: {e}")

def init_camera():
    global camera, camera_source
    try:
        # Mevcut kamerayı kapat
        if camera:
            camera.release()
            camera = None

        # Kaynak türüne göre kamera aç
        if isinstance(camera_source, str) and camera_source.startswith('rtsp://'):
            # RTSP Stream (thread örneğindeki gibi)
            print(f"🔗 RTSP stream'e bağlanılıyor: {camera_source}")
            camera = cv2.VideoCapture(camera_source, cv2.CAP_FFMPEG)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Düşük latency
        else:
            # Lokal Webcam
            print(f"📷 Lokal kamera açılıyor: {camera_source}")
            camera = cv2.VideoCapture(camera_source if isinstance(camera_source, int) else 0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not camera.isOpened():
            print("✗ Kamera açılamadı!")
            return False

        # Test frame al
        ret, _ = camera.read()
        if not ret:
            print("✗ Frame alınamadı!")
            camera.release()
            camera = None
            return False

        print("✓ Kamera başlatıldı")
        return True
    except Exception as e:
        print(f"✗ Kamera hatası: {e}")
        if camera:
            camera.release()
            camera = None
        return False

def run_model_inference(model_name, model, frame):
    """Tek model için tespitleri döndürür."""
    dets = []
    try:
        results = model(frame, conf=0.5)
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                dets.append({
                    'class': result.names[cls],
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2],
                    'model': model_name
                })
    except Exception as e:
        print(f"Detection hatası ({model_name}): {e}")
    return dets


def draw_detections_on_frame(frame, detections):
    """Var olan tespitleri frame üzerine çizer (bbox ve label)."""
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        conf = det['confidence']
        cls_name = det['class']
        model_name = det.get('model', 'unknown')

        color = (0, 255, 0)
        if 'yolov8s' in model_name:
            color = (255, 0, 0)
        elif 'yolov8n' in model_name:
            color = (0, 255, 255)
        elif 'yolov8m' in model_name:
            color = (255, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        label_text = f"{cls_name} {conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2

        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        cv2.rectangle(frame, (x1, y1 - text_h - baseline - 5), (x1 + text_w + 5, y1), color, -1)
        cv2.putText(frame, label_text, (x1 + 2, y1 - baseline - 2), font, font_scale, (255, 255, 255), thickness)

def process_frame(return_frame=False):
    global detection_results, stream_fps, detection_fps
    global fps_counter, fps_prev_time, detection_counter, detection_prev_time
    global latest_frame_base64, frame_skip_mod

    if not camera:
        return (None, None) if return_frame else None

    # Stream FPS Hesaplama (Thread örneğindeki gibi)
    fps_counter += 1
    now = time.time()
    if now - fps_prev_time >= 1.0:
        stream_fps = fps_counter
        fps_counter = 0
        fps_prev_time = now

    ret, frame = camera.read()
    if not ret:
        return (None, None) if return_frame else None

    with model_lock:
        models_snapshot = list(active_models.items())

    # Aktif model yoksa sadece frame'i göster
    if not models_snapshot:
        print("⚠ Aktif model yok - detection atlanıyor")
        detection_results = []
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        latest_frame_base64 = f"data:image/jpeg;base64,{img_base64}"
        if return_frame:
            return latest_frame_base64, frame
        return latest_frame_base64

    # Frame skip kontrolü (daha yüksek FPS için)
    do_infer = (frame_skip_mod == 0)
    frame_skip_mod = (frame_skip_mod + 1) % (CAMERA_SKIP_FRAMES + 1)

    if not do_infer:
        # Önceki tespitleri sadece çiz, inference yok
        if detection_results:
            draw_detections_on_frame(frame, detection_results)
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        latest_frame_base64 = f"data:image/jpeg;base64,{img_base64}"
        if return_frame:
            return latest_frame_base64, frame
        return latest_frame_base64

    # Detection başlangıç zamanı
    detection_start = time.time()

    # Inference için downscale (daha hızlı)
    inference_frame = frame
    scale_x = scale_y = 1.0
    if 0 < CAMERA_INFER_SCALE < 1.0:
        inference_frame = cv2.resize(frame, (0, 0), fx=CAMERA_INFER_SCALE, fy=CAMERA_INFER_SCALE)
        scale_x = frame.shape[1] / inference_frame.shape[1]
        scale_y = frame.shape[0] / inference_frame.shape[0]

    detections = []
    futures = []
    for model_name, model in models_snapshot:
        frame_copy = inference_frame.copy()
        futures.append(detection_executor.submit(run_model_inference, model_name, model, frame_copy))

    for fut in futures:
        try:
            dets = fut.result()
            # BBox'ları orijinal frame boyutuna ölçekle
            if scale_x != 1.0 or scale_y != 1.0:
                for d in dets:
                    x1, y1, x2, y2 = d['bbox']
                    d['bbox'] = [
                        int(x1 * scale_x), int(y1 * scale_y),
                        int(x2 * scale_x), int(y2 * scale_y)
                    ]
            detections.extend(dets)
        except Exception as e:
            print(f"✗ Detection future hatası: {e}")

    # Detection FPS hesapla (sadece infer yaptığımız kareler için)
    detection_counter += 1
    now = time.time()
    if now - detection_prev_time >= 1.0:
        detection_fps = detection_counter
        detection_counter = 0
        detection_prev_time = now

    # DEBUG: Detection sayısını logla (sadece tespit varsa)
    if len(detections) > 0:
        det_info = [f"{d['class']} ({d['confidence']:.2f})" for d in detections]
        print(f"🔍 {len(detections)} nesne tespit edildi! → {det_info}")

    detection_results = detections

    # Çizim ve encode
    draw_detections_on_frame(frame, detection_results)

    # Frame'i encode et (daha hafif - %80)
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    latest_frame_base64 = f"data:image/jpeg;base64,{img_base64}"

    if return_frame:
        return latest_frame_base64, frame
    return latest_frame_base64


def opencv_display_loop():
    """Flask'ten tetiklenen OpenCV penceresi"""
    global opencv_display_thread, camera_active, latest_frame_base64, camera, detection_results

    while camera_active and not display_stop_event.is_set():
        frame_data = process_frame(return_frame=True)
        if not frame_data:
            time.sleep(0.05)
            continue

        frame_base64, frame = frame_data
        if frame is None:
            time.sleep(0.05)
            continue

        latest_frame_base64 = frame_base64
        cv2.imshow("Smart IoT Kamera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            display_stop_event.set()
            break
        # Pencere kapatıldıysa döngüyü bitir
        if cv2.getWindowProperty("Smart IoT Kamera", cv2.WND_PROP_VISIBLE) < 1:
            display_stop_event.set()
            break

    camera_active = False
    if camera:
        camera.release()
        camera = None
    detection_results.clear()
    cv2.destroyAllWindows()
    opencv_display_thread = None

# ============ MQTT SETUP ============
mqtt_client = None
mqtt_client_lock = threading.Lock()

mqtt_status = {
    "connected": False,
    "last_error": None,
    "last_message_at": None,
    "subscribed_topic": None,
}
mqtt_status_lock = threading.Lock()


def _update_mqtt_status(**kwargs):
    with mqtt_status_lock:
        mqtt_status.update(kwargs)


def get_mqtt_status_snapshot():
    with mqtt_status_lock:
        return dict(mqtt_status)


def _safe_number(value):
    try:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str) and value.strip():
            n = float(value.strip())
            return int(n) if n.is_integer() else n
    except Exception:
        pass
    return value


def _lookup_key(data, keys):
    if not isinstance(data, dict):
        return None
    lower_map = {str(k).lower(): v for k, v in data.items()}
    for key in keys:
        if key in data:
            return data[key]
        k = str(key).lower()
        if k in lower_map:
            return lower_map[k]
    return None


def _normalize_sensor_payload(payload):
    if not isinstance(payload, dict):
        return {"raw_payload": payload}

    s1 = _lookup_key(payload, ["sensor1", "sensor_1", "s1", "node1"]) or {}
    s2 = _lookup_key(payload, ["sensor2", "sensor_2", "s2", "node2"]) or {}

    normalized = {}

    # Root seviyesindeki basit değerleri koru
    for key, value in payload.items():
        if not isinstance(value, (dict, list)):
            normalized[key] = _safe_number(value)

    temp1 = _lookup_key(payload, ["sensor1_temp", "temp1", "temperature1", "sensor_1_temp"])
    hum1 = _lookup_key(payload, ["sensor1_humidity", "humidity1", "hum1", "sensor_1_humidity"])
    temp2 = _lookup_key(payload, ["sensor2_temp", "temp2", "temperature2", "sensor_2_temp"])
    hum2 = _lookup_key(payload, ["sensor2_humidity", "humidity2", "hum2", "sensor_2_humidity"])

    # Nested sensör formatları
    if temp1 is None:
        temp1 = _lookup_key(s1, ["temp", "temperature", "sicaklik"])
    if hum1 is None:
        hum1 = _lookup_key(s1, ["humidity", "nem"])
    if temp2 is None:
        temp2 = _lookup_key(s2, ["temp", "temperature", "sicaklik"])
    if hum2 is None:
        hum2 = _lookup_key(s2, ["humidity", "nem"])

    # Tek sensör payload'larında root temp/humidity'i sensor1'e map et
    if temp1 is None:
        temp1 = _lookup_key(payload, ["temperature", "temp", "sicaklik"])
    if hum1 is None:
        hum1 = _lookup_key(payload, ["humidity", "nem"])

    if temp1 is not None:
        normalized["sensor1_temp"] = _safe_number(temp1)
    if hum1 is not None:
        normalized["sensor1_humidity"] = _safe_number(hum1)
    if temp2 is not None:
        normalized["sensor2_temp"] = _safe_number(temp2)
    if hum2 is not None:
        normalized["sensor2_humidity"] = _safe_number(hum2)

    return normalized


def on_mqtt_connect(client, userdata, flags, rc):
    if rc == 0:
        topic = get_mqtt_config().get("topic", "sensor/data")
        client.subscribe(topic)
        _update_mqtt_status(
            connected=True,
            last_error=None,
            subscribed_topic=topic,
        )
        print(f"✓ MQTT bağlandı ve subscribe edildi: {topic}")
    else:
        _update_mqtt_status(
            connected=False,
            last_error=f"MQTT bağlantı hatası rc={rc}",
        )
        print(f"✗ MQTT bağlantı hatası: {rc}")


def on_mqtt_disconnect(client, userdata, rc):
    # rc != 0 ise beklenmeyen kopma
    _update_mqtt_status(connected=False)
    if rc:
        _update_mqtt_status(last_error=f"MQTT bağlantısı koptu rc={rc}")


def on_mqtt_message(client, userdata, msg):
    global sensor_data
    try:
        data = json.loads(msg.payload.decode("utf-8", errors="ignore"))
        normalized = _normalize_sensor_payload(data)
        message_timestamp = _lookup_key(data, ["timestamp", "time", "ts"]) or datetime.now().isoformat()
        normalized["timestamp"] = str(message_timestamp)

        with sensor_lock:
            sensor_data['latest'] = normalized
            sensor_data['timestamp'] = datetime.now().isoformat()
            sensor_data['history'].append(normalized)

        _update_mqtt_status(
            connected=True,
            last_error=None,
            last_message_at=datetime.now().isoformat(),
            subscribed_topic=msg.topic,
        )

        socketio.emit('sensor_update', {
            'data': sensor_data['latest'],
            'timestamp': sensor_data['timestamp'],
            'history': list(sensor_data['history'])[-20:]
        })
        print(f"✓ Sensör verisi alındı")
    except Exception as e:
        _update_mqtt_status(last_error=f"MQTT mesaj parse hatası: {e}")
        print(f"✗ MQTT mesaj hatası: {e}")


def _stop_mqtt_client_locked():
    global mqtt_client
    if mqtt_client is None:
        return
    try:
        mqtt_client.loop_stop()
    except Exception:
        pass
    try:
        mqtt_client.disconnect()
    except Exception:
        pass
    mqtt_client = None
    _update_mqtt_status(connected=False)


def restart_mqtt_client():
    global mqtt_client

    cfg = get_mqtt_config()
    with mqtt_client_lock:
        _stop_mqtt_client_locked()

        try:
            mqtt_client = mqtt.Client(client_id=f"flask_subscriber_{os.getpid()}")
            mqtt_client.on_connect = on_mqtt_connect
            mqtt_client.on_disconnect = on_mqtt_disconnect
            mqtt_client.on_message = on_mqtt_message
            mqtt_client.connect(cfg["broker"], cfg["port"], cfg["keepalive"])
            mqtt_client.loop_start()
            _update_mqtt_status(
                connected=False,  # on_connect callback true'ya çekecek
                last_error=None,
                subscribed_topic=cfg["topic"],
            )
            print(
                f"✓ MQTT bağlantısı başlatıldı -> broker={cfg['broker']} "
                f"port={cfg['port']} topic={cfg['topic']}"
            )
            return True, None
        except Exception as e:
            _update_mqtt_status(
                connected=False,
                last_error=str(e),
                subscribed_topic=cfg["topic"],
            )
            mqtt_client = None
            print(f"⚠ MQTT bağlanamadı: {e}")
            return False, str(e)


restart_mqtt_client()

# ============ DATABASE ============
def init_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    c.execute('''CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        filename TEXT,
        content TEXT,
        model_name TEXT
    )''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        role TEXT,
        message TEXT
    )''')
    
    # YENİ: Chat sessions tablosu
    c.execute('''CREATE TABLE IF NOT EXISTS chat_sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )''')
    
    # YENİ: Chat messages tablosu (session'a bağlı)
    c.execute('''CREATE TABLE IF NOT EXISTS chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
    )''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS ai_models (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        provider TEXT,
        model_id TEXT,
        model_name TEXT,
        added_date TEXT,
        UNIQUE(provider, model_id)
    )''')
    
    conn.commit()
    conn.close()
    print("✓ Veritabanı hazırlandı")

init_db()
load_api_keys()  # API key'leri yükle
load_active_models()  # Kaydedilmiş YOLO modellerini yükle
load_camera_source()  # Kaydedilmiş kamera kaynağını yükle

# ============ FLASK ROUTES ============
@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/documents')
def documents():
    return render_template('documents.html')

@app.route('/chat')
def chat_page():
    return render_template('chat.html')

@app.route('/camera')
def camera_page():
    return render_template('index.html')

@app.route('/models')
def models_page():
    return render_template('models.html')

@app.route('/camera-fast')
def camera_fast_page():
    return render_template('control_panel.html')

@app.route('/api/system-info')
def system_info():
    try:
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)

        # Public IP
        try:
            public_ip = requests.get('https://api.ipify.org', timeout=5).text
        except:
            public_ip = 'N/A'
        
        # Location
        try:
            location = requests.get(f'https://ipapi.co/{public_ip}/json/', timeout=5).json()
            city = location.get('city', 'N/A')
            country = location.get('country_name', 'N/A')
            timezone = location.get('timezone', 'N/A')
            latitude = location.get('latitude')
            longitude = location.get('longitude')
        except:
            city = country = timezone = 'N/A'
            latitude = longitude = None

        # Weather (Open-Meteo, API key gerekmez)
        weather = {}
        try:
            if latitude and longitude:
                wresp = requests.get(
                    f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m",
                    timeout=5
                ).json()
                temp = None
                if isinstance(wresp, dict):
                    temp = wresp.get('current', {}).get('temperature_2m')
                    if temp is None:
                        temp = wresp.get('current_weather', {}).get('temperature')
                if temp is not None:
                    weather['temperature'] = round(float(temp), 1)
        except Exception as e:
            print(f"⚠ Hava durumu alınamadı: {e}")

        mqtt_cfg = get_mqtt_config()
        mqtt_runtime = get_mqtt_status_snapshot()

        return jsonify({
            'local_ip': local_ip,
            'public_ip': public_ip,
            'hostname': hostname,
            'city': city,
            'country': country,
            'timezone': timezone,
            'latitude': latitude,
            'longitude': longitude,
            'weather': weather,
            'mqtt': {
                'broker': mqtt_cfg.get('broker'),
                'port': mqtt_cfg.get('port'),
                'topic': mqtt_cfg.get('topic'),
                'connected': mqtt_runtime.get('connected', False),
                'last_error': mqtt_runtime.get('last_error'),
                'last_message_at': mqtt_runtime.get('last_message_at'),
            },
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/mqtt-config', methods=['GET', 'POST'])
def mqtt_config_api():
    if request.method == 'GET':
        cfg = get_mqtt_config()
        status = get_mqtt_status_snapshot()
        return jsonify({
            "broker": cfg["broker"],
            "port": cfg["port"],
            "topic": cfg["topic"],
            "keepalive": cfg["keepalive"],
            "connected": status.get("connected", False),
            "last_error": status.get("last_error"),
            "last_message_at": status.get("last_message_at"),
            "subscribed_topic": status.get("subscribed_topic"),
        })

    data = request.json or {}
    broker = str(data.get("broker", "")).strip()
    topic = str(data.get("topic", "")).strip()
    reconnect = data.get("reconnect", True)
    keepalive = data.get("keepalive", 60)

    try:
        port = int(data.get("port", 1883))
    except Exception:
        return jsonify({"error": "Port sayısal olmalı"}), 400

    if not broker:
        return jsonify({"error": "Broker boş olamaz"}), 400
    if not topic:
        return jsonify({"error": "Topic boş olamaz"}), 400
    if port < 1 or port > 65535:
        return jsonify({"error": "Port 1-65535 aralığında olmalı"}), 400

    try:
        keepalive = int(keepalive)
    except Exception:
        keepalive = 60
    keepalive = max(10, min(600, keepalive))

    save_mqtt_config(broker=broker, port=port, topic=topic, keepalive=keepalive)

    reconnect_flag = reconnect if isinstance(reconnect, bool) else str(reconnect).lower() in ("1", "true", "yes", "on")
    if reconnect_flag:
        ok, err = restart_mqtt_client()
    else:
        ok, err = True, None

    status = get_mqtt_status_snapshot()
    return jsonify({
        "status": "ok" if ok else "error",
        "broker": broker,
        "port": port,
        "topic": topic,
        "keepalive": keepalive,
        "connected": status.get("connected", False),
        "last_error": status.get("last_error") or err,
    }), (200 if ok else 500)


@app.route('/api/mqtt-reconnect', methods=['POST'])
def mqtt_reconnect_api():
    ok, err = restart_mqtt_client()
    status = get_mqtt_status_snapshot()
    return jsonify({
        "status": "ok" if ok else "error",
        "connected": status.get("connected", False),
        "last_error": status.get("last_error") or err,
    }), (200 if ok else 500)


# ============ WEB SEARCH & SCRAPE ============
def perform_web_search(query, max_results=3):
    """DuckDuckGo araması. duckduckgo_search yüklü değilse boş döner."""
    if not query or not DDG_AVAILABLE:
        return []
    try:
        with DDGS() as ddgs:
            results = []
            for r in ddgs.text(query, max_results=max_results):
                if not r:
                    continue
                results.append({
                    'title': r.get('title', ''),
                    'link': r.get('href') or r.get('url') or '',
                    'snippet': r.get('body') or r.get('snippet') or ''
                })
            return results
    except Exception as e:
        print(f"⚠ Web search hatası: {e}")
        return []


def fetch_url_content(url, max_length=1200):
    """Basit içerik çekme: h1/h2/h3/p metinleri toplar."""
    if not url:
        return ""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0 Safari/537.36",
            "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8"
        }
        resp = requests.get(url, timeout=8, headers=headers)
        if resp.status_code == 403:
            # Bazı siteler bot engelliyor; jina.ai proxy ile düz metin dene
            jina_url = f"https://r.jina.ai/{url}"
            try:
                resp = requests.get(jina_url, timeout=8, headers=headers)
            except Exception:
                pass
        resp.raise_for_status()
        html = resp.text
        if BS4_AVAILABLE:
            soup = BeautifulSoup(html, "html.parser")
            texts = []
            for tag in soup.find_all(["h1", "h2", "h3", "p"]):
                text = tag.get_text(" ", strip=True)
                if text:
                    texts.append(text)
            content = "\n".join(texts)
        else:
            # Basit fallback: h1/p etiketlerinden regex ile çıkar
            matches = re.findall(r"<(h1|h2|h3|p)[^>]*>(.*?)</\\1>", html, flags=re.IGNORECASE | re.DOTALL)
            texts = []
            for _, txt in matches:
                clean = re.sub(r"<[^>]+>", " ", txt)
                clean = re.sub(r"\\s+", " ", clean).strip()
                if clean:
                    texts.append(clean)
        content = "\n".join(texts)
        if not content and url and resp.url.startswith("https://r.jina.ai/"):
            # jina.ai metin döndürürse doğrudan kullan
            content = html
        if len(content) > max_length:
            content = content[:max_length] + "..."
        return content
    except Exception as e:
        print(f"⚠ URL fetch hatası ({url}): {e}")
        return ""


@app.route('/api/web-search', methods=['POST'])
def api_web_search():
    data = request.json or {}
    query = data.get('query', '').strip()
    if not query:
        return jsonify({'error': 'query gerekli'}), 400
    results = perform_web_search(query, max_results=5)
    return jsonify({'results': results, 'total': len(results)})


@app.route('/api/fetch-url', methods=['POST'])
def api_fetch_url():
    data = request.json or {}
    url = data.get('url', '').strip()
    if not url:
        return jsonify({'error': 'url gerekli'}), 400
    content = fetch_url_content(url)
    if not content:
        return jsonify({'error': 'İçerik alınamadı'}), 500
    return jsonify({'content': content})

# ============ CAMERA APIs ============
@app.route('/api/camera/<cam_id>')
def get_camera(cam_id):
    global camera_active, latest_frame_base64

    if not camera_active or not camera:
        return jsonify({'error': 'Kamera kapalı. Başlat düğmesini kullanın.'}), 503

    frame = latest_frame_base64 or process_frame()
    if frame is None:
        return jsonify({'error': 'Görüntü alınamadı'}), 500

    response = {
        'image': frame,
        'detections': detection_results,
        'stream_fps': stream_fps,
        'detection_fps': detection_fps,
        'active_models': list(active_models.keys())
    }

    # DEBUG: API response'u logla (spam yapmadan)
    # Her 30 request'te bir veya detection varsa logla
    import random
    if len(detection_results) > 0 or random.randint(1, 30) == 1:
        print(f"📡 API → {len(detection_results)} detections | FPS: {stream_fps} | Models: {list(active_models.keys())}")

    return jsonify(response)

@app.route('/api/camera/start', methods=['POST'])
def start_camera():
    global camera_active, opencv_display_thread, latest_frame_base64, frame_skip_mod

    # Önce varsa eski display thread'ini temizle
    if opencv_display_thread and opencv_display_thread.is_alive():
        display_stop_event.set()
        opencv_display_thread.join(timeout=2)

    # Kamera hazırlığı
    camera_active = True
    latest_frame_base64 = None
    frame_skip_mod = 0
    display_stop_event.clear()

    success = init_camera()
    if not success:
        camera_active = False
        return jsonify({'error': 'Kamera başlatılamadı'}), 500

    opencv_display_thread = threading.Thread(target=opencv_display_loop, daemon=True)
    opencv_display_thread.start()

    return jsonify({'status': 'ok', 'opencv_window': True})

@app.route('/api/camera/stop', methods=['POST'])
def stop_camera():
    global camera_active, camera, opencv_display_thread, detection_results, stream_fps, detection_fps, latest_frame_base64, frame_skip_mod
    camera_active = False
    display_stop_event.set()
    if opencv_display_thread and opencv_display_thread.is_alive():
        opencv_display_thread.join(timeout=2)
    if camera:
        camera.release()
        camera = None
    detection_results = []
    stream_fps = 0
    detection_fps = 0
    latest_frame_base64 = None
    frame_skip_mod = 0
    cv2.destroyAllWindows()
    return jsonify({'status': 'ok', 'opencv_window': False})

@app.route('/api/camera/status')
def camera_status():
    return jsonify({
        'active': camera_active,
        'opencv_window': opencv_display_thread is not None and opencv_display_thread.is_alive(),
        'stream_fps': stream_fps,
        'detection_fps': detection_fps,
        'detection_count': len(detection_results),
        'active_models': list(active_models.keys())
    })

@app.route('/api/camera/set-source', methods=['POST'])
def set_camera_source():
    """Kamera kaynağını değiştir (webcam veya RTSP)"""
    global camera_source, camera_active

    data = request.json or {}
    source = data.get('source')

    if source is None or (isinstance(source, str) and not source.strip()):
        return jsonify({'error': 'source gerekli'}), 400

    try:
        source_type = 'local'

        # Raw string ise temizle
        if isinstance(source, str):
            source = source.strip()

        # Sayısal kamera indexleri (0/1/2)
        if isinstance(source, (int, float)) or (isinstance(source, str) and source.isdigit()):
            idx = int(source)
            if idx < 0:
                return jsonify({'error': 'Kamera indexi negatif olamaz'}), 400
            camera_source = idx
            source_type = 'local'

        # Lokal kamera için alias'lar
        elif isinstance(source, str) and source.lower() in ['webcam', 'local', 'default']:
            camera_source = 0
            source_type = 'local'

        # RTSP URL
        elif isinstance(source, str) and source.startswith('rtsp://'):
            camera_source = source
            source_type = 'rtsp'

        else:
            return jsonify({'error': 'Kaynak sadece kamera indexi (0/1/2/...) veya rtsp:// URL olabilir'}), 400

        # Kaydet
        save_camera_source()
        # Ultra-fast kamera ile senkronize et
        fast_camera_config["video_source"] = camera_source

        # Kamerayı yeniden başlat (aktifse)
        if camera_active:
            success = init_camera()
            if not success:
                return jsonify({'error': 'Kamera başlatılamadı'}), 500

        return jsonify({'status': 'ok', 'source': camera_source, 'source_type': source_type})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/camera/get-source', methods=['GET'])
def get_camera_source():
    """Mevcut kamera kaynağını döndür"""
    source_type = 'rtsp' if isinstance(camera_source, str) and camera_source.startswith('rtsp://') else 'local'
    return jsonify({
        'source': camera_source,
        'source_type': source_type
    })

@app.route('/api/zoom', methods=['POST'])
def set_zoom():
    data = request.json
    zoom = data.get('zoom', 1.0)
    # Zoom implementasyonu
    return jsonify({'status': 'ok', 'zoom': zoom})

# ============ YOLO MODEL MANAGEMENT ============
@app.route('/api/yolo-models')
def get_yolo_models():
    with model_lock:
        return jsonify({
            'all_models': available_models,
            'active_models': list(active_models.keys())
        })

@app.route('/api/yolo-model/load', methods=['POST'])
def load_yolo_model():
    data = request.json
    model_file = data.get('model', '')

    if model_file not in available_models:
        return jsonify({'error': 'Model bulunamadı'}), 404

    try:
        with model_lock:
            if model_file not in active_models:
                # Model dosyası kontrolü
                model_path = model_file
                if not os.path.exists(model_path):
                    model_path = os.path.join('models', model_file)

                model = YOLO(model_path)
                active_models[model_file] = model
                print(f"✓ YOLO model yüklendi: {model_file}")
                save_active_models()  # Persist state
        return jsonify({'status': 'ok', 'model': model_file})
    except Exception as e:
        print(f"✗ Model yükleme hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/yolo-model/unload/<model_file>', methods=['POST'])
def unload_yolo_model(model_file):
    with model_lock:
        if model_file in active_models:
            del active_models[model_file]
            print(f"✓ YOLO model kaldırıldı: {model_file}")
            save_active_models()  # Persist state
    return jsonify({'status': 'ok'})


def detect_model_type(filename):
    """Model tipini dosya adından algıla"""
    filename_lower = filename.lower()
    
    # Classification
    if '-cls' in filename_lower or '_cls' in filename_lower or 'classify' in filename_lower:
        return 'classification'
    
    # Segmentation
    if '-seg' in filename_lower or '_seg' in filename_lower or 'segment' in filename_lower:
        return 'segmentation'
    
    # Pose
    if '-pose' in filename_lower or '_pose' in filename_lower or 'keypoint' in filename_lower:
        return 'pose'
    
    # Default: Detection
    return 'detection'


@app.route('/api/yolo-model/upload', methods=['POST'])
def upload_yolo_model():
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya gerekli'}), 400
    
    file = request.files['file']
    model_name = request.form.get('model_name', '').strip()
    
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi'}), 400
    
    if not file.filename.endswith('.pt'):
        return jsonify({'error': 'Sadece .pt dosyaları'}), 400
    
    try:
        os.makedirs('models', exist_ok=True)
        filepath = os.path.join('models', file.filename)
        file.save(filepath)
        
        # Model tipini algıla (GELİŞTİRİLMİŞ)
        model_type = detect_model_type(file.filename)
        
        # Model boyutunu al
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        
        # Model adı verilmemişse dosya adını kullan
        if not model_name:
            model_name = file.filename.replace('.pt', '').replace('_', ' ').replace('-', ' ').title()
        
        # available_models'e ekle (GELİŞTİRİLMİŞ)
        available_models[file.filename] = {
            'name': model_name,
            'size': f'{size_mb:.1f} MB',
            'speed': 'Custom',
            'type': 'custom',
            'model_type': model_type  # EKLENEN
        }
        
        print(f"✓ YOLO model yüklendi: {file.filename} → {model_name} ({size_mb:.1f} MB, {model_type})")
        
        return jsonify({
            'status': 'ok',
            'filename': file.filename,
            'model_name': model_name,
            'model_type': model_type,  # EKLENEN
            'size': f'{size_mb:.1f} MB'
        })
    except Exception as e:
        print(f"✗ Model upload hatası: {e}")
        return jsonify({'error': str(e)}), 500



@app.route('/api/yolo-model/delete/<model_file>', methods=['POST'])
def delete_yolo_model(model_file):
    try:
        # Sadece custom modelleri sil
        if model_file in available_models and available_models[model_file].get('type') == 'custom':
            # Aktifse kaldır
            with model_lock:
                if model_file in active_models:
                    del active_models[model_file]
            
            # Dosyayı sil
            filepath = os.path.join('models', model_file)
            if os.path.exists(filepath):
                os.remove(filepath)
            
            # available_models'den çıkar
            del available_models[model_file]
            
            print(f"✓ YOLO model silindi: {model_file}")
            return jsonify({'status': 'ok'})
        else:
            return jsonify({'error': 'Builtin modeller silinemez'}), 400
    except Exception as e:
        print(f"✗ Model silme hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/yolo-model/rename', methods=['POST'])
def rename_yolo_model():
    try:
        data = request.json
        model_file = data.get('model_file', '').strip()
        new_name = data.get('new_name', '').strip()
        
        if not model_file or not new_name:
            return jsonify({'error': 'Model dosyası ve yeni isim gerekli'}), 400
        
        if model_file not in available_models:
            return jsonify({'error': 'Model bulunamadı'}), 404
        
        if available_models[model_file].get('type') != 'custom':
            return jsonify({'error': 'Sadece custom modellerin ismi değiştirilebilir'}), 400
        
        # İsmi güncelle
        available_models[model_file]['name'] = new_name
        
        print(f"✓ YOLO model ismi değiştirildi: {model_file} → {new_name}")
        return jsonify({'status': 'ok', 'model_file': model_file, 'new_name': new_name})
        
    except Exception as e:
        print(f"✗ Model isim değiştirme hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/yolo-model/add', methods=['POST'])
def add_yolo_model():
    """Dropdown'dan model ekle (dosya olmadan)"""
    try:
        data = request.json
        model_file = data.get('model_file', '').strip()
        model_name = data.get('model_name', '').strip()
        
        if not model_file or not model_name:
            return jsonify({'error': 'Model dosyası ve ismi gerekli'}), 400
        
        if not model_file.endswith('.pt'):
            return jsonify({'error': 'Model dosyası .pt uzantılı olmalı'}), 400
        
        # Model tipini belirle
        model_type = 'detection'
        if '-seg' in model_file:
            model_type = 'segmentation'
        elif '-pose' in model_file:
            model_type = 'pose'
        elif '-cls' in model_file:
            model_type = 'classification'
        
        # Boyut bilinmiyor (henüz dosya yok)
        size = 'Unknown'
        
        # available_models'e ekle
        available_models[model_file] = {
            'name': model_name,
            'size': size,
            'type': 'builtin',
            'model_type': model_type
        }
        
        print(f"✓ YOLO model eklendi: {model_file} → {model_name}")
        return jsonify({'status': 'ok', 'model_file': model_file, 'model_name': model_name})
        
    except Exception as e:
        print(f"✗ Model ekleme hatası: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/test-image', methods=['POST'])
def test_image():
    """Tek fotoğraf üzerinde model testi"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'Görsel bulunamadı'}), 400
        
        if 'model' not in request.form:
            return jsonify({'error': 'Model seçilmedi'}), 400
        
        image_file = request.files['image']
        model_name = request.form['model']
        
        # Görsel oku
        image_bytes = image_file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Görsel okunamadı'}), 400
        
        # Model yükle (eğer yüklü değilse)
        with model_lock:
            if model_name not in active_models:
                model_path = model_name if os.path.exists(model_name) else os.path.join('models', model_name)
                if not os.path.exists(model_path):
                    return jsonify({'error': f'Model dosyası bulunamadı: {model_name}'}), 404
                active_models[model_name] = YOLO(model_path)
            
            model = active_models[model_name]
        
        # Model tipini belirle
        model_info = available_models.get(model_name, {})
        model_type = model_info.get('model_type', 'detection')
        
        # Inference
        results = model(img, conf=0.5, verbose=False)
        result = results[0]
        
        # Model tipine göre sonuç hazırla
        response_data = {
            'model_name': model_name,
            'model_type': model_type,
            'image_size': img.shape[:2]
        }
        
        # CLASSIFICATION
        if model_type == 'classification':
            if hasattr(result, 'probs') and result.probs is not None:
                top5_indices = result.probs.top5
                top5_conf = result.probs.top5conf.tolist()
                
                classifications = []
                for idx, conf in zip(top5_indices, top5_conf):
                    classifications.append({
                        'class': result.names[idx],
                        'confidence': float(conf)
                    })
                
                response_data['classifications'] = classifications
                response_data['top_class'] = classifications[0]['class'] if classifications else 'Unknown'
                response_data['top_confidence'] = classifications[0]['confidence'] if classifications else 0.0
            else:
                response_data['error'] = 'Classification sonucu bulunamadı'
        
        # DETECTION
        elif model_type == 'detection':
            detections = []
            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    detections.append({
                        'class': result.names[cls],
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2]
                    })
                    
                    # BBox çiz
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    label = f"{result.names[cls]} {conf:.2f}"
                    cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            response_data['detections'] = detections
            response_data['detection_count'] = len(detections)
        
        # SEGMENTATION
        elif model_type == 'segmentation':
            detections = []
            if result.boxes is not None and len(result.boxes) > 0:
                for i, box in enumerate(result.boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    detections.append({
                        'class': result.names[cls],
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2],
                        'has_mask': True
                    })
                    
                    # BBox ve mask çiz
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    label = f"{result.names[cls]} {conf:.2f}"
                    cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Mask overlay
                if hasattr(result, 'masks') and result.masks is not None:
                    masks = result.masks.data.cpu().numpy()
                    for mask in masks:
                        mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]))
                        mask_resized = (mask_resized > 0.5).astype(np.uint8)
                        color_mask = np.zeros_like(img)
                        color_mask[:, :, 1] = mask_resized * 255  # Green channel
                        img = cv2.addWeighted(img, 1.0, color_mask, 0.3, 0)
            
            response_data['detections'] = detections
            response_data['detection_count'] = len(detections)
        
        # POSE
        elif model_type == 'pose':
            poses = []
            if result.keypoints is not None:
                for kp in result.keypoints:
                    keypoints_data = kp.xy.cpu().numpy()[0]
                    conf_data = kp.conf.cpu().numpy()[0] if hasattr(kp, 'conf') else None
                    
                    keypoints = []
                    for i, (x, y) in enumerate(keypoints_data):
                        keypoints.append({
                            'x': float(x),
                            'y': float(y),
                            'confidence': float(conf_data[i]) if conf_data is not None else 1.0
                        })
                        
                        # Keypoint çiz
                        if x > 0 and y > 0:
                            cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)
                    
                    poses.append({'keypoints': keypoints})
            
            response_data['poses'] = poses
            response_data['pose_count'] = len(poses)
        
        # Sonuç görselini encode et
        _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        response_data['result_image'] = f"data:image/jpeg;base64,{img_base64}"
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"✗ Test image hatası: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500



# ============ AI CONFIG ============
@app.route('/api/ai-providers')
def get_ai_providers():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT provider, model_id, model_name FROM ai_models ORDER BY added_date DESC')
    saved_models = c.fetchall()
    conn.close()
    
    groq_models = {}
    gemini_models = {}
    
    for provider, model_id, model_name in saved_models:
        if provider == 'groq':
            groq_models[model_id] = model_name
        elif provider == 'gemini':
            gemini_models[model_id] = model_name
    
    providers = {
        'providers': [
            {'id': 'groq', 'name': 'Groq', 'models': groq_models},
            {'id': 'gemini', 'name': 'Gemini', 'models': gemini_models}
        ]
    }
    return jsonify(providers)

@app.route('/api/ai-config', methods=['POST'])
def set_ai_config():
    global groq_client, groq_api_key, gemini_client, gemini_api_key, active_ai
    
    data = request.json
    provider = data.get('provider', '').strip()
    api_key = data.get('api_key', '').strip()
    model = data.get('model', '').strip()
    
    if not all([provider, api_key]):
        return jsonify({'error': 'Eksik parametreler (provider ve api_key gerekli)'}), 400
    
    # Model verilmemişse default kullan - GÜNCEL MODELLER
    if not model:
        if provider == 'groq':
            model = 'llama-3.1-8b-instant'  # Aralık 2024 - En yeni Groq model
        elif provider == 'gemini':
            model = 'gemini-2.5-flash-exp'  # Aralık 2024 - En yeni Gemini model
    
    try:
        if provider == 'groq':
            with groq_lock:
                test_client = Groq(api_key=api_key)
                # Test et
                test_client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "test"}],
                    max_tokens=10
                )
                groq_api_key = api_key
                groq_client = test_client
                active_ai = {'provider': 'groq', 'model': model}
            
            # Kaydet
            save_api_keys()
            print(f"✓ Groq ayarlandı ve kaydedildi: {model}")
            return jsonify({'status': 'ok', 'provider': 'groq', 'model': model})
        
        elif provider == 'gemini' and GEMINI_AVAILABLE:
            with gemini_lock:
                genai.configure(api_key=api_key)
                test_model = genai.GenerativeModel(model)
                # Test et
                test_model.generate_content("test")
                gemini_api_key = api_key
                gemini_client = test_model
                active_ai = {'provider': 'gemini', 'model': model}
            
            # Kaydet
            save_api_keys()
            print(f"✓ Gemini ayarlandı ve kaydedildi: {model}")
            return jsonify({'status': 'ok', 'provider': 'gemini', 'model': model})
        
        return jsonify({'error': 'Geçersiz provider veya Gemini kütüphanesi yüklü değil'}), 400
    except Exception as e:
        error_msg = str(e)
        print(f"✗ AI config hatası: {error_msg}")
        
        # Hata mesajını daha anlaşılır yap
        if 'decommissioned' in error_msg.lower():
            error_msg = f"Model devre dışı bırakılmış. Lütfen güncel bir model seçin."
        elif 'invalid_api_key' in error_msg.lower():
            error_msg = "Geçersiz API key"
        
        return jsonify({'error': error_msg}), 500

@app.route('/api/ai-key/delete/<provider>', methods=['POST'])
def delete_ai_key(provider):
    """API key silme endpoint'i"""
    if provider not in ['groq', 'gemini']:
        return jsonify({'error': 'Geçersiz provider'}), 400
    
    if delete_api_key(provider):
        return jsonify({'status': 'ok', 'provider': provider})
    else:
        return jsonify({'error': 'Silme başarısız'}), 500

@app.route('/api/ai-status')
def ai_status():
    return jsonify({
        'groq_connected': groq_client is not None,
        'gemini_connected': gemini_client is not None,
        'current_provider': active_ai.get('provider'),
        'current_model': active_ai.get('model')
    })

@app.route('/api/ai-models', methods=['GET'])
def get_ai_models():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, provider, model_id, model_name, added_date FROM ai_models ORDER BY added_date DESC')
    models = []
    for row in c.fetchall():
        models.append({
            'id': row[0], 'provider': row[1], 'model_id': row[2],
            'model_name': row[3], 'added_date': row[4]
        })
    conn.close()
    return jsonify(models)

@app.route('/api/ai-model/add', methods=['POST'])
def add_ai_model():
    data = request.json
    provider = data.get('provider', '').strip()
    model_id = data.get('model_id', '').strip()
    model_name = data.get('model_name', '').strip()
    
    if not all([provider, model_id, model_name]):
        return jsonify({'error': 'Eksik parametreler'}), 400
    
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('INSERT OR REPLACE INTO ai_models (provider, model_id, model_name, added_date) VALUES (?, ?, ?, ?)',
                  (provider, model_id, model_name, datetime.now().isoformat()))
        conn.commit()
        conn.close()
        return jsonify({'status': 'ok', 'provider': provider, 'model': model_name})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai-model/delete/<int:model_id>', methods=['POST'])
def delete_ai_model(model_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('DELETE FROM ai_models WHERE id = ?', (model_id,))
        conn.commit()
        conn.close()
        return jsonify({'status': 'ok'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/api-keys-status')
def api_keys_status():
    return jsonify({
        'groq': groq_api_key is not None,
        'groq_masked': f"{groq_api_key[:10]}...{groq_api_key[-4:]}" if groq_api_key else None,
        'gemini': gemini_api_key is not None,
        'gemini_masked': f"{gemini_api_key[:10]}...{gemini_api_key[-4:]}" if gemini_api_key else None
    })

# ============ DOCUMENT UPLOAD ============
@app.route('/api/document-upload', methods=['POST'])
def upload_document():
    global faiss_index, faiss_metadata
    
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya gerekli'}), 400
    
    file = request.files['file']
    model_name = request.form.get('model_name', 'default')
    
    if file.filename == '':
        return jsonify({'error': 'Dosya secilmedi'}), 400
    
    try:
        content = ""
        filename = file.filename
        file_content = file.read()
        
        print(f"\n📥 Dosya yükleniyor: {filename} ({len(file_content)} bytes)")
        
        if filename.endswith('.pdf'):
            try:
                pdf_reader = PyPDF2.PdfReader(BytesIO(file_content))
                print(f"📄 PDF sayfaları: {len(pdf_reader.pages)}")
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        content += text + "\n"
            except Exception as e:
                print(f"✗ PDF hatası: {e}")
                return jsonify({'error': f'PDF okuma hatası: {e}'}), 400
        
        elif filename.endswith('.txt'):
            content = file_content.decode('utf-8', errors='ignore')
            print(f"📝 TXT: {len(content)} karakter")
        
        elif filename.endswith('.md'):
            content = file_content.decode('utf-8', errors='ignore')
            print(f"📑 MD: {len(content)} karakter")
        
        elif filename.endswith('.json'):
            content = json.dumps(json.loads(file_content.decode('utf-8')), indent=2, ensure_ascii=False)
            print(f"📊 JSON: {len(content)} karakter")
        
        else:
            return jsonify({'error': 'Desteklenmeyen dosya türü'}), 400
        
        content = content.strip()
        if not content:
            return jsonify({'error': 'Dosya boş'}), 400
        
        print(f"✓ İçerik okundu: {len(content)} karakter")
        
        result = ingest_text_content(content, filename=filename, model_name=model_name)
        
        print(f"✓ {result['added']} parça FAISS'a eklendi\n")
        
        return jsonify({
            'status': 'ok',
            'filename': filename,
            'size': len(content),
            'chunks': result['added']
        })
    
    except Exception as e:
        print(f"✗ Yükleme hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/import-web', methods=['POST'])
def import_web():
    data = request.json or {}
    url = data.get('url', '').strip()
    model_name = data.get('model_name', 'web')
    if not url:
        return jsonify({'error': 'url gerekli'}), 400
    content = fetch_url_content(url)
    if not content:
        return jsonify({'error': 'İçerik alınamadı'}), 500
    filename = f"web-{re.sub(r'[^a-zA-Z0-9]+', '_', url)[:50]}.txt"
    result = ingest_text_content(content, filename=filename, model_name=model_name)
    return jsonify({
        'status': 'ok',
        'filename': filename,
        'chunks': result['added'],
        'doc_id': result.get('doc_id')
    })

@app.route('/api/import-youtube', methods=['POST'])
def import_youtube():
    data = request.json or {}
    url = data.get('url', '').strip()
    model_name = data.get('model_name', 'youtube')

    if not url:
        return jsonify({'error': 'url gerekli'}), 400

    # Bu kontrol global değişkenine bağlı, aynen bıraktım
    if not YT_TRANSCRIPT_AVAILABLE:
        return jsonify({'error': 'youtube-transcript-api kurulu değil'}), 500

    # 1. Video ID Ayıklama (Regex aynen korundu)
    vid_match = None
    patterns = [
        r'(?:v=)([\w-]{11})',               # watch?v=
        r'youtu\.be/([\w-]{11})',           # youtu.be/ID
        r'shorts/([\w-]{11})',              # shorts/ID
        r'embed/([\w-]{11})',               # embed/ID
        r'^([\w-]{11})$'                    # sadece ID
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            vid_match = m
            break
            
    if not vid_match:
        return jsonify({'error': 'Geçerli YouTube linki bulunamadı'}), 400
        
    video_id = vid_match.group(1)

    try:
        # 2. YENİ YÖNTEM: Nesne oluşturup fetch etme
        from youtube_transcript_api import YouTubeTranscriptApi
        
        # API nesnesini başlat
        ytt_api = YouTubeTranscriptApi()
        
        # Transkripti çek (Dönen veri nesne listesidir)
        transcript_obj = ytt_api.fetch(video_id, languages=['tr', 'en'])
        
        # 3. Metni Birleştirme
        # Yeni API'de dönen her parça bir nesnedir, .text özelliği ile erişilir
        transcript_text = " ".join([snippet.text for snippet in transcript_obj])
        
    except Exception as e:
        # Hata detayını loglamak veya döndürmek
        print(f"YouTube Transcript Hatası: {e}")
        return jsonify({'error': f'Transcript alınamadı: {str(e)}'}), 500

    # 4. İçeriği kaydetme (ingest_text_content fonksiyonunun senin kodunda tanımlı olduğunu varsayıyorum)
    filename = f"youtube_{video_id}.txt"
    try:
        result = ingest_text_content(transcript_text, filename=filename, model_name=model_name)
        
        return jsonify({
            'status': 'ok',
            'filename': filename,
            'chunks': result.get('added', []), # .get ile hata riskini azaltalım
            'doc_id': result.get('doc_id')
        })
    except Exception as e:
        return jsonify({'error': f'İçeriğe alma hatası: {str(e)}'}), 500

@app.route('/api/documents')
def get_documents():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT * FROM documents ORDER BY id DESC LIMIT 100')
    docs = [{'id': r[0], 'timestamp': r[1], 'filename': r[2], 'content': r[3], 'model_name': r[4]} for r in c.fetchall()]
    conn.close()
    return jsonify(docs)

@app.route('/api/document-delete/<int:doc_id>', methods=['POST'])
def delete_document(doc_id):
    global faiss_index, faiss_metadata    
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('DELETE FROM documents WHERE id = ?', (doc_id,))
        conn.commit()
        conn.close()
        
        faiss_metadata = [m for m in faiss_metadata if m['metadata']['document_id'] != doc_id]
        
        if faiss_metadata and embeddings:
            dimension = EMBED_DIM if embeddings else 384
            faiss_index = faiss.IndexFlatIP(dimension)
            
            for item in faiss_metadata:
                embedding = embeddings.embed_query(item['content'])
                vector = np.array([embedding], dtype='float32')
                faiss.normalize_L2(vector)
                faiss_index.add(vector)
        
        save_faiss_index()
        
        return jsonify({'status': 'ok'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============ RAG SEARCH ============
def retrieve_documents(query, top_k=5):
    global faiss_index, faiss_metadata
    
    if not faiss_index or faiss_index.ntotal == 0 or not embeddings or not query.strip():
        return []
    
    try:
        query_embedding = embeddings.embed_query(query)
        query_vector = np.array([query_embedding], dtype='float32')
        faiss.normalize_L2(query_vector)
        
        k = min(top_k * 2, faiss_index.ntotal)
        scores, indices = faiss_index.search(query_vector, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < len(faiss_metadata):
                score = float(scores[0][i])
                relevance = max(0.0, min(1.0, score))
                
                results.append({
                    'content': faiss_metadata[idx]['content'],
                    'relevance': relevance,
                    'metadata': faiss_metadata[idx].get('metadata', {})
                })
        
        results = sorted(results, key=lambda x: x['relevance'], reverse=True)[:top_k]
        
        print(f"✓ Query: '{query}' - {len(results)} sonuç")
        return results
    except Exception as e:
        print(f"✗ Arama hatası: {e}")
        return []

@app.route('/api/search-documents', methods=['POST'])
def search_documents_api():
    data = request.json
    query = data.get('query', '').strip()
    
    if not query:
        return jsonify({'error': 'Arama metni boş'}), 400
    
    try:
        results = retrieve_documents(query, top_k=10)
        return jsonify({
            'query': query,
            'results': results,
            'total': len(results)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/faiss-status')
def faiss_status():
    index_size = faiss_index.ntotal if faiss_index else 0
    return jsonify({
        'embeddings_loaded': embeddings is not None,
        'embed_dim': EMBED_DIM,
        'index_exists': os.path.exists(FAISS_INDEX_PATH),
        'metadata_exists': os.path.exists(FAISS_METADATA_PATH),
        'index_size': int(index_size),
        'metadata_count': len(faiss_metadata),
    })

@app.route('/api/faiss-rebuild', methods=['POST'])
def faiss_rebuild():
    global faiss_index, faiss_metadata
    if not embeddings:
        return jsonify({'error': 'Embeddings modeli yüklenemedi'}), 500
    
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT id, filename, content, model_name, timestamp FROM documents')
        rows = c.fetchall()
        conn.close()
        
        faiss_index = faiss.IndexFlatIP(EMBED_DIM)
        faiss_metadata = []
        
        chunk_count = 0
        for row in rows:
            doc_id, filename, content, model_name, timestamp = row
            if not content:
                continue
            
            chunks = text_splitter.split_text(content) or [content]
            for i, chunk in enumerate(chunks):
                if not chunk.strip() or len(chunk.strip()) < 10:
                    continue
                
                embedding = embeddings.embed_query(chunk)
                vector = np.array([embedding], dtype='float32')
                faiss.normalize_L2(vector)
                faiss_index.add(vector)
                
                faiss_metadata.append({
                    'content': chunk,
                    'metadata': {
                        'filename': filename,
                        'model_name': model_name,
                        'chunk_index': i,
                        'document_id': doc_id,
                        'timestamp': timestamp
                    }
                })
                chunk_count += 1
        
        save_faiss_index()
        
        return jsonify({
            'status': 'ok',
            'documents': len(rows),
            'chunks': chunk_count
        })
    except Exception as e:
        print(f"✗ FAISS rebuild hatası: {e}")
        return jsonify({'error': str(e)}), 500

# ============ CHAT ============
@socketio.on('send_message')
def handle_message(data):
    user_message = data.get('message', '').strip()
    provider = data.get('provider', 'groq')
    model = data.get('model', '')
    use_documents = data.get('use_documents', False)
    use_web = data.get('use_web', False)
    
    if not user_message:
        emit('chat_response', {'error': 'Mesaj boş'})
        return
    
    if provider == 'groq' and not groq_client:
        emit('chat_response', {'error': 'Groq API ayarlanmadı'})
        return
    
    if provider == 'gemini' and not gemini_client:
        emit('chat_response', {'error': 'Gemini API ayarlanmadı'})
        return
    
    try:
        if 'chat_history' not in session:
            session['chat_history'] = []
        
        context = ""
        relevant_docs = []
        web_results = []
        if use_documents:
            relevant_docs = retrieve_documents(user_message, top_k=3)
            if relevant_docs:
                context = "\n\nİlgili Bilgiler:\n"
                for i, doc in enumerate(relevant_docs[:3], 1):
                    context += f"\nKaynak {i}:\n{doc['content'][:500]}\n"
        
        if use_web:
            web_results = perform_web_search(user_message, max_results=3)
            if web_results:
                context += "\n\nWeb Sonuçları:\n"
                for i, item in enumerate(web_results, 1):
                    title = item.get('title') or 'Başlık yok'
                    snippet = item.get('snippet') or ''
                    link = item.get('link') or ''
                    context += f"{i}. {title}\n{snippet}\n{link}\n"
        
        system_prompt = f"""Sen bir tarım uzmanı AI asistanısın.
SADECE tarım ile ilgili soruları cevapla.
Türkçe cevap ver.
{context}"""
        
        if provider == 'groq':
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(session['chat_history'][-10:])
            messages.append({"role": "user", "content": user_message})
            
            with groq_lock:
                response = groq_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=800,
                    temperature=0.7
                )
            
            assistant_message = response.choices[0].message.content
        
        elif provider == 'gemini':
            prompt = f"{system_prompt}\n\nKullanıcı: {user_message}"
            response = genai.GenerativeModel(model).generate_content(prompt)
            assistant_message = response.text
        
        if relevant_docs:
            assistant_message += "\n\n📚 Kaynaklar:"
            for i, doc in enumerate(relevant_docs[:3], 1):
                filename = doc['metadata'].get('filename', 'N/A')
                relevance = int(doc['relevance'] * 100)
                assistant_message += f"\n{i}. {filename} (%{relevance})"
        
        if use_web and web_results:
            assistant_message += "\n\n🌐 Web:"
            for i, item in enumerate(web_results, 1):
                title = item.get('title') or 'Başlık yok'
                link = item.get('link') or ''
                assistant_message += f"\n{i}. {title} - {link}"
        
        session['chat_history'].append({"role": "user", "content": user_message})
        session['chat_history'].append({"role": "assistant", "content": assistant_message})
        session.modified = True
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO chat_history (timestamp, role, message) VALUES (?, ?, ?)",
                  (datetime.now().isoformat(), 'user', user_message))
        c.execute("INSERT INTO chat_history (timestamp, role, message) VALUES (?, ?, ?)",
                  (datetime.now().isoformat(), 'assistant', assistant_message))
        conn.commit()
        conn.close()
        
        emit('chat_response', {
            'user': user_message,
            'assistant': assistant_message,
            'sources': len(relevant_docs)
        })
    
    except Exception as e:
        print(f"✗ Chat hatası: {e}")
        emit('chat_response', {'error': str(e)})

@app.route('/api/chat-sessions')
def get_chat_sessions():
    """Tüm chat session'larını listele (YENİ SİSTEM)"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Session'ları al, her birinin mesaj sayısını hesapla
        c.execute('''
            SELECT 
                s.id, 
                s.title, 
                s.created_at, 
                s.updated_at,
                COUNT(m.id) as message_count
            FROM chat_sessions s
            LEFT JOIN chat_messages m ON s.id = m.session_id
            GROUP BY s.id
            ORDER BY s.updated_at DESC
        ''')
        
        sessions = []
        for row in c.fetchall():
            sessions.append({
                'id': row[0],
                'title': row[1],
                'date': row[3],  # updated_at
                'messages': []  # Frontend dolduracak
            })
        
        conn.close()
        return jsonify(sessions)
    except Exception as e:
        print(f"✗ Session listesi hatası: {e}")
        return jsonify([]), 500

@app.route('/api/chat-session/<session_id>')
def get_chat_session(session_id):
    """Belirli bir session'ın tüm mesajlarını getir"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Session bilgisi
        c.execute('SELECT title, created_at FROM chat_sessions WHERE id = ?', (session_id,))
        session_row = c.fetchone()
        
        if not session_row:
            conn.close()
            return jsonify({'error': 'Session bulunamadı'}), 404
        
        # Mesajları al
        c.execute('''
            SELECT role, content, timestamp 
            FROM chat_messages 
            WHERE session_id = ? 
            ORDER BY timestamp ASC
        ''', (session_id,))
        
        messages = []
        for row in c.fetchall():
            messages.append({
                'role': row[0],
                'text': row[1],
                'time': row[2]
            })
        
        conn.close()
        
        return jsonify({
            'id': session_id,
            'title': session_row[0],
            'date': session_row[1],
            'messages': messages
        })
        
    except Exception as e:
        print(f"✗ Session yükleme hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat-session/create', methods=['POST'])
def create_chat_session():
    """Yeni session oluştur"""
    try:
        data = request.json
        session_id = data.get('id')
        title = data.get('title', 'Yeni Sohbet')
        created_at = data.get('date', datetime.now().isoformat())
        
        if not session_id:
            return jsonify({'error': 'Session ID gerekli'}), 400
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute('''
            INSERT INTO chat_sessions (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
        ''', (session_id, title, created_at, created_at))
        
        conn.commit()
        conn.close()
        
        return jsonify({'status': 'ok', 'id': session_id})
        
    except Exception as e:
        print(f"✗ Session oluşturma hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat-session/save-message', methods=['POST'])
def save_chat_message():
    """Session'a mesaj kaydet"""
    try:
        data = request.json
        session_id = data.get('session_id')
        role = data.get('role')  # 'user' veya 'assistant'
        content = data.get('content')
        timestamp = data.get('timestamp', datetime.now().isoformat())
        
        if not all([session_id, role, content]):
            return jsonify({'error': 'Eksik parametreler'}), 400
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Mesajı kaydet
        c.execute('''
            INSERT INTO chat_messages (session_id, role, content, timestamp)
            VALUES (?, ?, ?, ?)
        ''', (session_id, role, content, timestamp))
        
        # Session'ın updated_at'ini güncelle
        c.execute('''
            UPDATE chat_sessions 
            SET updated_at = ? 
            WHERE id = ?
        ''', (timestamp, session_id))
        
        conn.commit()
        conn.close()
        
        return jsonify({'status': 'ok'})
        
    except Exception as e:
        print(f"✗ Mesaj kaydetme hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat-session/delete/<session_id>', methods=['POST'])
def delete_chat_session_new(session_id):
    """Session'ı sil (YENİ SİSTEM)"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Mesajları sil
        c.execute('DELETE FROM chat_messages WHERE session_id = ?', (session_id,))
        # Session'ı sil
        c.execute('DELETE FROM chat_sessions WHERE id = ?', (session_id,))
        
        conn.commit()
        conn.close()
        
        return jsonify({'status': 'ok'})
        
    except Exception as e:
        print(f"✗ Session silme hatası: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat-sessions-old')
def get_chat_sessions_old():
    """ESKİ SİSTEM - Tarih bazlı session'lar"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''SELECT DATE(timestamp) as date, COUNT(*) as count 
                 FROM chat_history 
                 GROUP BY DATE(timestamp) 
                 ORDER BY date DESC LIMIT 20''')
    sessions = [{'date': row[0], 'message_count': row[1]} for row in c.fetchall()]
    conn.close()
    return jsonify(sessions)

@app.route('/api/chat-delete/<string:date>', methods=['POST'])
def delete_chat_session(date):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE DATE(timestamp) = ?", (date,))
    conn.commit()
    conn.close()
    return jsonify({'status': 'ok'})

# ============ ULTRA-FAST MULTI-THREAD CAMERA SYSTEM V2 ============
# Her model ayrı thread'de - maksimum performans
# Düzeltmeler: OpenCV tekrar açılma, FPS düşüklüğü, thread yönetimi

class MultiThreadCameraSystem:
    """Thread-safe multi-model kamera sistemi"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._instance_counter = 0
        self._system_lock = threading.Lock()
        self.reset()
    
    def reset(self):
        """Tüm state'i sıfırla"""
        self.is_running = False
        self.stop_requested = False
        self.active_models = []
        self.fps = 0
        self.detection_fps = 0
        self.detections = {}
        self.detection_count = 0
        self.status = "HAZIR"
        
        # Frame paylaşımı
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.frame_ready = threading.Event()
        self.frame_count = 0
        
        # Her model için sonuç
        self.model_results = {}
        self.results_lock = threading.Lock()
        
        # Thread referansları
        self.threads = []
        self.current_instance_id = 0
    
    def get_new_instance_id(self):
        """Her başlatma için benzersiz ID"""
        with self._system_lock:
            self._instance_counter += 1
            return self._instance_counter
    
    def get_state(self):
        """Thread-safe state getter"""
        return {
            "is_running": self.is_running,
            "active_models": list(self.active_models),
            "fps": self.fps,
            "detection_fps": self.detection_fps,
            "detections": dict(self.detections),
            "detection_count": self.detection_count,
            "status": self.status
        }

# Global instance
_camera_system = MultiThreadCameraSystem()

# Config
fast_camera_config = {
    "video_source": 0,
    "camera_width": 640,
    "camera_height": 480,
    "inference_width": 320,
    "inference_height": 320,
    "confidence": 0.45,
    "max_det": 30,
    "skip_frames": 1,
}

# Varsayılan kaynak: kayıtlı camera_source ile senkronize
fast_camera_config["video_source"] = camera_source

# Model cache
_model_cache = {}
_model_cache_lock = threading.Lock()


def _get_or_load_model(model_key):
    """Model'i cache'den al veya yükle"""
    global _model_cache
    
    with _model_cache_lock:
        if model_key in _model_cache:
            return _model_cache[model_key]
    
    # active_models'den kontrol et
    if model_key in active_models:
        with _model_cache_lock:
            _model_cache[model_key] = active_models[model_key]
        return active_models[model_key]
    
    # Yükle
    try:
        print(f"  → Model yükleniyor: {model_key}")
        model_path = model_key if os.path.exists(model_key) else os.path.join('models', model_key)
        model = YOLO(model_path)
        
        # Warmup
        dummy = np.zeros((fast_camera_config["inference_height"], 
                          fast_camera_config["inference_width"], 3), dtype=np.uint8)
        model.predict(dummy, verbose=False)
        
        with _model_cache_lock:
            _model_cache[model_key] = model
        
        print(f"  ✓ Model hazır: {model_key}")
        return model
    except Exception as e:
        print(f"  ✗ Model yükleme hatası ({model_key}): {e}")
        return None


def _frame_capture_worker(instance_id):
    """THREAD: Frame yakalama"""
    global _camera_system
    
    print(f"[CAPTURE-{instance_id}] Thread başladı")
    
    source = fast_camera_config["video_source"]
    cap = cv2.VideoCapture(source)
    
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, fast_camera_config["camera_width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, fast_camera_config["camera_height"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 60)
    
    if not cap.isOpened():
        print(f"[CAPTURE-{instance_id}] ❌ HATA: Kamera açılamadı!")
        _camera_system.status = "HATA: Kamera açılamadı"
        _camera_system.stop_requested = True
        return
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAPTURE-{instance_id}] Kamera açıldı: {actual_width}x{actual_height}")
    
    frame_count = 0
    fps_time = time.time()
    fps = 0
    
    while not _camera_system.stop_requested:
        ret, frame = cap.read()
        
        if not ret:
            time.sleep(0.001)
            continue
        
        if frame.shape[1] != fast_camera_config["camera_width"] or \
           frame.shape[0] != fast_camera_config["camera_height"]:
            frame = cv2.resize(frame, (fast_camera_config["camera_width"], 
                                       fast_camera_config["camera_height"]))
        
        with _camera_system.frame_lock:
            _camera_system.current_frame = frame
            _camera_system.frame_count += 1
        _camera_system.frame_ready.set()
        
        frame_count += 1
        now = time.time()
        if now - fps_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_time = now
            _camera_system.fps = fps
    
    cap.release()
    print(f"[CAPTURE-{instance_id}] Thread durdu - Son FPS: {fps}")


def _model_inference_worker(model_key, model_color, instance_id):
    """THREAD: Model inference (her model için ayrı)"""
    global _camera_system
    
    print(f"[MODEL-{model_key}-{instance_id}] Thread başladı")
    
    model = _get_or_load_model(model_key)
    if model is None:
        print(f"[MODEL-{model_key}-{instance_id}] Model yüklenemedi, thread sonlanıyor")
        return
    
    inference_count = 0
    fps_time = time.time()
    model_fps = 0
    last_frame_id = -1
    skip_counter = 0
    
    while not _camera_system.stop_requested:
        if not _camera_system.frame_ready.wait(timeout=0.1):
            continue
        
        with _camera_system.frame_lock:
            if _camera_system.current_frame is None:
                continue
            current_frame_id = _camera_system.frame_count
            
            if current_frame_id == last_frame_id:
                continue
            
            frame = _camera_system.current_frame.copy()
            last_frame_id = current_frame_id
        
        if fast_camera_config["skip_frames"] > 0:
            skip_counter += 1
            if skip_counter <= fast_camera_config["skip_frames"]:
                continue
            skip_counter = 0
        
        inference_frame = cv2.resize(frame, (fast_camera_config["inference_width"], 
                                              fast_camera_config["inference_height"]))
        
        try:
            results = model.predict(
                inference_frame,
                conf=fast_camera_config["confidence"],
                verbose=False,
                max_det=fast_camera_config["max_det"]
            )
            
            boxes = []
            detected_classes = []
            
            scale_x = fast_camera_config["camera_width"] / fast_camera_config["inference_width"]
            scale_y = fast_camera_config["camera_height"] / fast_camera_config["inference_height"]
            
            for r in results:
                if r.boxes is not None and len(r.boxes) > 0:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        cls = int(box.cls[0])
                        name = model.names[cls]
                        conf = float(box.conf[0])
                        
                        boxes.append({
                            'x1': int(x1 * scale_x),
                            'y1': int(y1 * scale_y),
                            'x2': int(x2 * scale_x),
                            'y2': int(y2 * scale_y),
                            'label': f"{model_key.replace('.pt', '')}: {name} {conf:.2f}",
                            'color': model_color,
                            'class': name,
                            'conf': conf
                        })
                        detected_classes.append(name)
            
            with _camera_system.results_lock:
                _camera_system.model_results[model_key] = {
                    'boxes': boxes,
                    'classes': list(set(detected_classes)),
                    'count': len(boxes),
                    'fps': model_fps
                }
            
            inference_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                model_fps = inference_count
                inference_count = 0
                fps_time = now
                
        except Exception as e:
            print(f"[MODEL-{model_key}] Inference hatası: {e}")
            time.sleep(0.01)
    
    print(f"[MODEL-{model_key}-{instance_id}] Thread durdu - Son FPS: {model_fps}")


def _display_worker(instance_id):
    """THREAD: OpenCV Display"""
    global _camera_system
    
    window_name = f"DRONE Vision - Multi-Model"
    print(f"[DISPLAY-{instance_id}] Pencere açılıyor: {window_name}")
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, fast_camera_config["camera_width"], 
                     fast_camera_config["camera_height"])
    
    frame_count = 0
    fps_time = time.time()
    display_fps = 0
    
    start_wait = time.time()
    while _camera_system.current_frame is None and not _camera_system.stop_requested:
        if time.time() - start_wait > 10:
            print(f"[DISPLAY-{instance_id}] ❌ Timeout: Frame gelmedi!")
            _camera_system.stop_requested = True
            break
        
        blank = np.zeros((fast_camera_config["camera_height"], 
                          fast_camera_config["camera_width"], 3), dtype=np.uint8)
        cv2.putText(blank, "Kamera baslatiliyor...", (50, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow(window_name, blank)
        if cv2.waitKey(100) & 0xFF in [ord('q'), 27]:
            _camera_system.stop_requested = True
            break
    
    while not _camera_system.stop_requested:
        with _camera_system.frame_lock:
            if _camera_system.current_frame is None:
                time.sleep(0.001)
                continue
            display_frame = _camera_system.current_frame.copy()
        
        with _camera_system.results_lock:
            all_results = dict(_camera_system.model_results)
        
        total_detections = 0
        detection_fps_sum = 0
        model_count = 0
        
        for model_key, result in all_results.items():
            model_count += 1
            detection_fps_sum += result.get('fps', 0)
            
            for box in result.get('boxes', []):
                x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
                color = box['color']
                label = box['label']
                
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(display_frame, (x1, y1 - th - 10), (x1 + tw + 5, y1), color, -1)
                cv2.putText(display_frame, label, (x1 + 2, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                total_detections += 1
        
        frame_count += 1
        now = time.time()
        if now - fps_time >= 1.0:
            display_fps = frame_count
            frame_count = 0
            fps_time = now
            
            avg_det_fps = detection_fps_sum // max(model_count, 1)
            _camera_system.detection_fps = avg_det_fps
            _camera_system.detection_count = total_detections
            
            detections_dict = {}
            for model_key, result in all_results.items():
                detections_dict[model_key] = result.get('classes', [])
            _camera_system.detections = detections_dict
            
            _camera_system.status = f"ÇALIŞIYOR - {display_fps} FPS"
        
        fps_color = (0, 255, 0) if display_fps >= 30 else (0, 165, 255) if display_fps >= 20 else (0, 0, 255)
        cv2.putText(display_frame, f"Display: {display_fps} FPS", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        cv2.putText(display_frame, f"Camera: {_camera_system.fps} FPS", (10, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        y_offset = 85
        for model_key, result in all_results.items():
            model_fps = result.get('fps', 0)
            model_count = result.get('count', 0)
            text = f"{model_key}: {model_fps} FPS ({model_count} obj)"
            cv2.putText(display_frame, text, (10, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 22
        
        cv2.putText(display_frame, f"Total: {total_detections} detections", (10, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        cv2.putText(display_frame, "Press 'Q' or 'ESC' to exit", 
                    (10, fast_camera_config["camera_height"] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        cv2.imshow(window_name, display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print(f"[DISPLAY-{instance_id}] Kapatma isteği alındı (key: {key})")
            _camera_system.stop_requested = True
            break
    
    try:
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
    except:
        pass
    
    print(f"[DISPLAY-{instance_id}] Pencere kapatıldı")


def fast_vision_start(model_keys):
    """Kamera sistemini başlat"""
    global _camera_system
    
    if _camera_system.is_running:
        print("⚠ Sistem zaten çalışıyor, önce durduruluyor...")
        fast_vision_stop()
        time.sleep(0.5)
    
    _camera_system.reset()
    
    instance_id = _camera_system.get_new_instance_id()
    _camera_system.current_instance_id = instance_id
    
    if not model_keys:
        print("❌ HATA: Model listesi boş!")
        _camera_system.status = "HATA: Model seçilmedi"
        return False
    
    _camera_system.is_running = True
    _camera_system.active_models = list(model_keys)
    _camera_system.status = "BAŞLATILIYOR..."
    
    print("\n" + "=" * 70)
    print(f"🚀 ULTRA-FAST MULTI-THREAD CAMERA V2 (Instance #{instance_id})")
    print("=" * 70)
    print(f"📹 Kamera: {fast_camera_config['video_source']}")
    print(f"📐 Çözünürlük: {fast_camera_config['camera_width']}x{fast_camera_config['camera_height']}")
    print(f"🔍 Inference: {fast_camera_config['inference_width']}x{fast_camera_config['inference_height']}")
    print(f"🧠 Modeller ({len(model_keys)} adet - HER BİRİ AYRI THREAD):")
    for m in model_keys:
        print(f"   • {m}")
    print("⌨️  Kapatmak için 'Q' veya 'ESC' tuşuna basın")
    print("=" * 70 + "\n")
    
    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 255),
        (255, 128, 0),
    ]
    
    capture_thread = threading.Thread(
        target=_frame_capture_worker,
        args=(instance_id,),
        daemon=True,
        name=f"Capture-{instance_id}"
    )
    capture_thread.start()
    _camera_system.threads.append(capture_thread)
    
    time.sleep(0.3)
    if _camera_system.stop_requested:
        return False
    
    for i, model_key in enumerate(model_keys):
        color = colors[i % len(colors)]
        
        model_thread = threading.Thread(
            target=_model_inference_worker,
            args=(model_key, color, instance_id),
            daemon=True,
            name=f"Model-{model_key}-{instance_id}"
        )
        model_thread.start()
        _camera_system.threads.append(model_thread)
    
    time.sleep(0.5)
    
    _camera_system.status = "AKTİF"
    
    _display_worker(instance_id)
    
    _fast_vision_cleanup(instance_id)
    
    return True


def fast_vision_stop():
    """Kamera sistemini durdur"""
    global _camera_system
    
    if not _camera_system.is_running:
        return
    
    print("\n⏹ Sistem durduruluyor...")
    _camera_system.stop_requested = True
    _camera_system.frame_ready.set()
    
    for t in _camera_system.threads:
        if t.is_alive():
            t.join(timeout=2.0)
    
    _camera_system.is_running = False
    _camera_system.status = "DURDURULDU"
    
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except:
        pass
    
    print("✓ Sistem durduruldu\n")


def _fast_vision_cleanup(instance_id):
    """İç temizlik fonksiyonu"""
    global _camera_system
    
    print(f"\n[CLEANUP-{instance_id}] Temizlik yapılıyor...")
    
    _camera_system.stop_requested = True
    _camera_system.frame_ready.set()
    
    for t in _camera_system.threads:
        if t.is_alive():
            t.join(timeout=2.0)
    
    _camera_system.is_running = False
    _camera_system.status = "DURDURULDU"
    _camera_system.fps = 0
    _camera_system.detection_fps = 0
    _camera_system.detection_count = 0
    _camera_system.model_results = {}
    _camera_system.threads = []
    
    print(f"[CLEANUP-{instance_id}] Tamamlandı\n")


# ============ FLASK API ENDPOINTS (ULTRA-FAST) ============

# Ultra-fast kamera, ayrı process'te çalıştırılır (opencv_thread_yolo.py).
FAST_CAMERA_WORKER_SCRIPT = os.path.join(os.path.dirname(__file__), 'opencv_thread_yolo.py')
FAST_CAMERA_WORKER_CONFIG = os.path.join(os.path.dirname(__file__), 'camera_fast_config.json')
FAST_CAMERA_WORKER_STATE = os.path.join(os.path.dirname(__file__), 'camera_fast_state.json')
FAST_CAMERA_WORKER_PID = os.path.join(os.path.dirname(__file__), 'camera_fast_pid.json')
FAST_CAMERA_WORKER_LOG = os.path.join(os.path.dirname(__file__), 'camera_fast.log')

_fast_worker_lock = threading.Lock()
_fast_worker_process = None


def _atomic_write_json(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def _read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def _pid_alive(pid):
    try:
        if not pid:
            return False
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def _is_our_fast_worker_pid(pid):
    """Stale pid dosyasının yanlış process'i öldürmesini engelle."""
    try:
        pid = int(pid)
    except Exception:
        return False

    proc_cmdline = f"/proc/{pid}/cmdline"
    if not os.path.exists(proc_cmdline):
        return False

    try:
        with open(proc_cmdline, "rb") as f:
            raw = f.read()
        cmdline = raw.decode(errors="ignore")
        # cmdline NUL-separated, substring kontrolü yeterli
        script_name = os.path.basename(FAST_CAMERA_WORKER_SCRIPT)
        return script_name in cmdline
    except Exception:
        return False


def _get_worker_pid_fallback():
    data = _read_json(FAST_CAMERA_WORKER_PID, default={})
    pid = data.get("pid")
    try:
        return int(pid) if pid else None
    except Exception:
        return None


def _stop_fast_camera_worker_locked():
    global _fast_worker_process

    pid = None
    running = False

    if _fast_worker_process is not None:
        pid = _fast_worker_process.pid
        running = _fast_worker_process.poll() is None
    else:
        pid = _get_worker_pid_fallback()
        running = _pid_alive(pid)
        if running and pid and not _is_our_fast_worker_pid(pid):
            # Güvenli değilse dokunma (PID reuse riski)
            running = False

    if pid and running:
        try:
            if _fast_worker_process is not None and _fast_worker_process.poll() is None:
                _fast_worker_process.terminate()
            else:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass

        deadline = time.time() + 3.0
        while time.time() < deadline and _pid_alive(pid):
            time.sleep(0.1)

        if _pid_alive(pid):
            try:
                if _fast_worker_process is not None and _fast_worker_process.poll() is None:
                    _fast_worker_process.kill()
                else:
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

    _fast_worker_process = None
    try:
        _atomic_write_json(FAST_CAMERA_WORKER_PID, {"pid": None, "stopped_at": datetime.now().isoformat()})
    except Exception:
        pass

    # State'i web için kapalı göster
    state = _read_json(FAST_CAMERA_WORKER_STATE, default={})
    state.update({
        "is_running": False,
        "status": state.get("status") if state.get("status") == "HATA" else "DURDURULDU",
        "last_update": datetime.now().isoformat(),
    })
    try:
        _atomic_write_json(FAST_CAMERA_WORKER_STATE, state)
    except Exception:
        pass


def _start_fast_camera_worker(models, config_updates=None):
    global _fast_worker_process

    with _fast_worker_lock:
        _stop_fast_camera_worker_locked()

        cfg = dict(fast_camera_config)
        if isinstance(config_updates, dict):
            for k, v in config_updates.items():
                if k in cfg:
                    cfg[k] = v

        # Kaynak: kayıtlı camera_source ile senkron kalsın
        cfg["video_source"] = cfg.get("video_source", camera_source)
        cfg["models"] = list(models or [])

        # UI hızlı gelsin diye ilk state'i yaz
        _atomic_write_json(FAST_CAMERA_WORKER_STATE, {
            "is_running": True,
            "active_models": cfg["models"],
            "fps": 0,
            "detection_fps": 0,
            "detections": {},
            "detection_count": 0,
            "status": "BAŞLATILIYOR...",
            "pid": None,
            "last_update": datetime.now().isoformat(),
        })

        _atomic_write_json(FAST_CAMERA_WORKER_CONFIG, cfg)

        with open(FAST_CAMERA_WORKER_LOG, "a", encoding="utf-8") as logf:
            env = dict(os.environ)
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            _fast_worker_process = subprocess.Popen(
                [sys.executable, FAST_CAMERA_WORKER_SCRIPT, "--config", FAST_CAMERA_WORKER_CONFIG, "--state", FAST_CAMERA_WORKER_STATE],
                cwd=os.path.dirname(__file__),
                stdout=logf,
                stderr=logf,
                env=env,
            )

        _atomic_write_json(FAST_CAMERA_WORKER_PID, {"pid": _fast_worker_process.pid, "started_at": datetime.now().isoformat()})
        return _fast_worker_process.pid


def _get_fast_camera_state():
    global _fast_worker_process

    with _fast_worker_lock:
        running = False
        if _fast_worker_process is not None:
            running = _fast_worker_process.poll() is None
            if not running:
                _fast_worker_process = None

        state = _read_json(FAST_CAMERA_WORKER_STATE, default={
            "is_running": False,
            "active_models": [],
            "fps": 0,
            "detection_fps": 0,
            "detections": {},
            "detection_count": 0,
            "status": "HAZIR",
        })

        if not running:
            pid = _get_worker_pid_fallback()
            running = _pid_alive(pid)

        if not running and state.get("is_running"):
            state["is_running"] = False
            if state.get("status") != "HATA":
                state["status"] = "DURDURULDU"

        state["process_running"] = bool(running)
        return state

@app.route('/api/camera-fast/control', methods=['POST'])
def fast_camera_control():
    """Ultra-fast kamera kontrolü"""
    data = request.json or {}
    cmd = (data.get('command') or '').strip().lower()
    models = data.get('models') or ['yolov8n.pt']
    config_updates = data.get('config') or {}

    if not isinstance(models, list):
        models = [str(models)]

    if cmd == 'start':
        if isinstance(config_updates, dict):
            for k, v in config_updates.items():
                if k in fast_camera_config:
                    fast_camera_config[k] = v

        # Kaynak: UI video_source gönderirse kullan (int veya rtsp string), yoksa kayıtlı camera_source
        if isinstance(config_updates, dict) and "video_source" in config_updates:
            fast_camera_config["video_source"] = config_updates["video_source"]
        else:
            fast_camera_config["video_source"] = camera_source

        pid = _start_fast_camera_worker(models, config_updates=config_updates)
        return jsonify({"status": "success", "message": f"Sistem başlatılıyor - {len(models)} model", "pid": pid})

    if cmd == 'stop':
        with _fast_worker_lock:
            _stop_fast_camera_worker_locked()
        return jsonify({"status": "success", "message": "Sistem durduruldu"})

    return jsonify({"status": "error", "message": f"Geçersiz komut: {cmd}"}), 400


@app.route('/api/camera-fast/status')
def fast_camera_status():
    """Ultra-fast kamera durumu"""
    return jsonify(_get_fast_camera_state())


@app.route('/api/camera-fast/models')
def fast_camera_models():
    """Mevcut modeller ve bilgileri"""
    import glob
    
    model_files = glob.glob('*.pt') + glob.glob('models/*.pt')
    
    models = {}
    for f in model_files:
        name = os.path.basename(f)
        if 'yolov8n' in name:
            models[name] = {"name": "YOLOv8 Nano", "speed": "Çok Hızlı", "accuracy": "Düşük"}
        elif 'yolov8s' in name:
            models[name] = {"name": "YOLOv8 Small", "speed": "Hızlı", "accuracy": "Orta"}
        elif 'yolov8m' in name:
            models[name] = {"name": "YOLOv8 Medium", "speed": "Orta", "accuracy": "İyi"}
        elif 'yolov8l' in name:
            models[name] = {"name": "YOLOv8 Large", "speed": "Yavaş", "accuracy": "Çok İyi"}
        elif 'yolov8x' in name:
            models[name] = {"name": "YOLOv8 XLarge", "speed": "En Yavaş", "accuracy": "En İyi"}
        else:
            models[name] = {"name": name, "speed": "Bilinmiyor", "accuracy": "Bilinmiyor"}
    
    if not models:
        models = {
            "yolov8n.pt": {"name": "YOLOv8 Nano", "speed": "Çok Hızlı", "accuracy": "Düşük"},
            "yolov8s.pt": {"name": "YOLOv8 Small", "speed": "Hızlı", "accuracy": "Orta"},
            "yolov8m.pt": {"name": "YOLOv8 Medium", "speed": "Orta", "accuracy": "İyi"},
        }
    
    return jsonify(models)


@app.route('/api/camera-fast/config', methods=['GET', 'POST'])
def fast_camera_config_api():
    """Kamera konfigürasyonu"""
    if request.method == 'GET':
        return jsonify(fast_camera_config)
    
    elif request.method == 'POST':
        data = request.json
        for key, value in data.items():
            if key in fast_camera_config:
                fast_camera_config[key] = value
        return jsonify({"status": "success", "config": fast_camera_config})


# ============ START ============
if __name__ == '__main__':
    print("\n" + "="*50)
    print("Smart IoT Dashboard Başladı")
    print("="*50)
    print("Dashboard: http://localhost:5000")
    print("Kamera: http://localhost:5000/camera")
    print("Dökümanlar: http://localhost:5000/documents")
    print("Chat: http://localhost:5000/chat")
    print("Modeller: http://localhost:5000/models")
    print("Ultra-Fast Kamera: http://localhost:5000/camera-fast")
    print("="*50 + "\n")
    
    try:
        socketio.run(app, host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\nKapatılıyor...")
        if camera:
            camera.release()
        with mqtt_client_lock:
            _stop_mqtt_client_locked()
