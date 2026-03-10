#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
🌾 TARIM DRONE İZLEME SİSTEMİ - Terminal Uygulaması
=============================================================================
TÜBİTAK Lise Projesi

Özellikler:
- RTSP/Webcam ile görüntü işleme (OpenCV penceresi)
- Çoklu YOLO model desteği (paralel çalışma)
- Groq AI ile sohbet (Llama 3.1-8b)
- MQTT ile sensör verisi okuma
- SQLite veritabanı ile veri saklama
- CSV export desteği
- Profesyonel dosyalama yapısı

Gereksinimler:
    pip install opencv-python ultralytics paho-mqtt groq colorama pandas

Kullanım:
    python terminal.py

Yazarlar: [Proje Ekibi]
Tarih: 2024
=============================================================================
"""

import os
import sys
import json
import time
import threading
import csv
import sqlite3
from datetime import datetime
from collections import deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
DEFAULT_MQTT_BROKER = os.environ.get("MQTT_BROKER", "localhost").strip() or "localhost"

# Renk desteği
try:
    from colorama import init, Fore, Back, Style
    init()
except ImportError:
    # Colorama yoksa basit renkler
    class Fore:
        RED = GREEN = YELLOW = CYAN = MAGENTA = WHITE = RESET = ''
    class Style:
        BRIGHT = RESET_ALL = ''

import cv2
import numpy as np

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    print(f"{Fore.YELLOW}⚠ pandas yüklü değil, CSV export çalışmayacak{Style.RESET_ALL}")
    PANDAS_AVAILABLE = False

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    print(f"{Fore.RED}❌ ultralytics yüklü değil! pip install ultralytics{Style.RESET_ALL}")
    YOLO_AVAILABLE = False

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    print(f"{Fore.YELLOW}⚠ paho-mqtt yüklü değil, sensör verisi alınamayacak{Style.RESET_ALL}")
    MQTT_AVAILABLE = False

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    print(f"{Fore.YELLOW}⚠ groq yüklü değil, AI sohbet çalışmayacak{Style.RESET_ALL}")
    GROQ_AVAILABLE = False


# =============================================================================
# DİZİN YAPISI - Termux tarzı profesyonel dosyalama
# =============================================================================

DIRS = {
    'config': 'config',
    'models': 'models',
    'models_custom': 'models/custom',
    'data': 'data',
    'logs': 'logs',
    'database': 'database',
    'exports': 'exports'
}

for dir_name in DIRS.values():
    Path(dir_name).mkdir(parents=True, exist_ok=True)


# =============================================================================
# GLOBAL DEĞİŞKENLER
# =============================================================================

# Ayar dosyası
CONFIG_FILE = "config/config.json"
DB_FILE = "database/sensor_data.db"

# Varsayılan ayarlar
DEFAULT_CONFIG = {
    "camera": {
        "source": 0,  # 0 = webcam, "rtsp://..." = RTSP stream
        "width": 640,
        "height": 480
    },
    "models": [
        {
            "name": "yolov8n.pt",
            "path": "yolov8n.pt",
            "enabled": True
        }
    ],
    "inference": {
        "width": 416,
        "height": 416,
        "confidence": 0.5
    },
    "mqtt": {
        "broker": DEFAULT_MQTT_BROKER,
        "port": 1883,
        "topic": "sensor/data"
    },
    "groq": {
        "api_key": "",
        "model": "llama-3.1-8b-instant"
    }
}

# Global state
config = {}
sensor_data = {
    "pitch": None,
    "roll": None,
    "temperature": None,
    "humidity": None,
    "pressure": None,
    "lux": None,
    "uv_index": None,
    "timestamp": None
}

sensor_history = deque(maxlen=100)
sensor_lock = threading.Lock()

# Kamera sistemi
camera_running = False
camera_stop_event = threading.Event()

# MQTT client
mqtt_client = None
mqtt_connected = False

# Groq client
groq_client = None


# =============================================================================
# SQLite VERİTABANI YÖNETİMİ
# =============================================================================

class SensorDatabase:
    """SQLite ile sensör verisi yönetimi"""
    
    def __init__(self, db_path=DB_FILE):
        self.db_path = db_path
        self.conn = None
        self.init_database()
    
    def init_database(self):
        """Veritabanını başlat"""
        try:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            cursor = self.conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sensor_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    pitch REAL,
                    roll REAL,
                    temperature REAL,
                    humidity REAL,
                    pressure REAL,
                    lux REAL,
                    uv_index REAL
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_timestamp 
                ON sensor_data(timestamp)
            ''')
            
            self.conn.commit()
            print(f"{Fore.GREEN}✓ Veritabanı hazır: {self.db_path}{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.RED}✗ Veritabanı hatası: {e}{Style.RESET_ALL}")
    
    def insert_data(self, data):
        """Veri ekle"""
        try:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO sensor_data 
                (timestamp, pitch, roll, temperature, humidity, pressure, lux, uv_index)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data.get('timestamp', datetime.now().isoformat()),
                data.get('pitch'),
                data.get('roll'),
                data.get('temperature'),
                data.get('humidity'),
                data.get('pressure'),
                data.get('lux'),
                data.get('uv_index')
            ))
            self.conn.commit()
        except Exception as e:
            print(f"{Fore.RED}✗ Veritabanı kayıt hatası: {e}{Style.RESET_ALL}")
    
    def get_all_data(self):
        """Tüm verileri al"""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT * FROM sensor_data ORDER BY timestamp DESC')
            return cursor.fetchall()
        except Exception as e:
            print(f"{Fore.RED}✗ Veri okuma hatası: {e}{Style.RESET_ALL}")
            return []
    
    def get_recent_data(self, limit=100):
        """Son N kaydı al"""
        try:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT * FROM sensor_data 
                ORDER BY timestamp DESC 
                LIMIT ?
            ''', (limit,))
            return cursor.fetchall()
        except Exception as e:
            print(f"{Fore.RED}✗ Veri okuma hatası: {e}{Style.RESET_ALL}")
            return []
    
    def export_to_csv(self, output_path=None):
        """CSV'ye export et"""
        if not PANDAS_AVAILABLE:
            print(f"{Fore.RED}❌ pandas yüklü değil!{Style.RESET_ALL}")
            return False
        
        try:
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"exports/sensor_data_{timestamp}.csv"
            
            cursor = self.conn.cursor()
            cursor.execute('SELECT * FROM sensor_data ORDER BY timestamp')
            data = cursor.fetchall()
            
            if not data:
                print(f"{Fore.YELLOW}⚠ Export edilecek veri yok{Style.RESET_ALL}")
                return False
            
            columns = ['id', 'timestamp', 'pitch', 'roll', 'temperature', 
                      'humidity', 'pressure', 'lux', 'uv_index']
            df = pd.DataFrame(data, columns=columns)
            df.to_csv(output_path, index=False, encoding='utf-8')
            
            print(f"{Fore.GREEN}✓ CSV export başarılı: {output_path}{Style.RESET_ALL}")
            print(f"  Toplam {len(data)} kayıt")
            return True
        except Exception as e:
            print(f"{Fore.RED}✗ CSV export hatası: {e}{Style.RESET_ALL}")
            return False
    
    def get_stats(self):
        """İstatistikler"""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT COUNT(*) FROM sensor_data')
            total = cursor.fetchone()[0]
            
            cursor.execute('''
                SELECT MIN(timestamp), MAX(timestamp) 
                FROM sensor_data
            ''')
            dates = cursor.fetchone()
            
            return {
                'total': total,
                'first_date': dates[0] if dates[0] else 'Yok',
                'last_date': dates[1] if dates[1] else 'Yok'
            }
        except Exception as e:
            print(f"{Fore.RED}✗ İstatistik hatası: {e}{Style.RESET_ALL}")
            return {'total': 0, 'first_date': 'Yok', 'last_date': 'Yok'}
    
    def close(self):
        """Bağlantıyı kapat"""
        if self.conn:
            self.conn.close()


# Global veritabanı
sensor_db = SensorDatabase()


# =============================================================================
# AYAR YÖNETİMİ
# =============================================================================

def load_config():
    """Ayarları JSON dosyasından yükle"""
    global config
    
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                config = json.load(f)
            print(f"{Fore.GREEN}✓ Ayarlar yüklendi: {CONFIG_FILE}{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.RED}✗ Ayar yükleme hatası: {e}{Style.RESET_ALL}")
            config = DEFAULT_CONFIG.copy()
    else:
        config = DEFAULT_CONFIG.copy()
        save_config()
        print(f"{Fore.YELLOW}⚠ Varsayılan ayarlar oluşturuldu{Style.RESET_ALL}")

    env_broker = os.environ.get("MQTT_BROKER", "").strip()
    if env_broker:
        config.setdefault("mqtt", {})
        config["mqtt"]["broker"] = env_broker


def save_config():
    """Ayarları JSON dosyasına kaydet"""
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        print(f"{Fore.GREEN}✓ Ayarlar kaydedildi{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}✗ Ayar kaydetme hatası: {e}{Style.RESET_ALL}")


# =============================================================================
# MQTT SENSÖR OKUMA
# =============================================================================

def on_mqtt_connect(client, userdata, flags, rc):
    """MQTT bağlantı callback"""
    global mqtt_connected
    if rc == 0:
        topic = config.get('mqtt', {}).get('topic', 'sensor/data')
        client.subscribe(topic)
        mqtt_connected = True
        print(f"{Fore.GREEN}✓ MQTT bağlandı, topic: {topic}{Style.RESET_ALL}")
    else:
        mqtt_connected = False
        print(f"{Fore.RED}✗ MQTT bağlantı hatası: {rc}{Style.RESET_ALL}")


def on_mqtt_message(client, userdata, msg):
    """MQTT mesaj callback - Gelen verileri SQLite'a kaydet"""
    global sensor_data
    
    try:
        payload = json.loads(msg.payload.decode())
        
        with sensor_lock:
            sensor_data = {
                "pitch": payload.get('pitch'),
                "roll": payload.get('roll'),
                "temperature": payload.get('temperature'),
                "humidity": payload.get('humidity'),
                "pressure": payload.get('pressure'),
                "lux": payload.get('lux'),
                "uv_index": payload.get('uv_index'),
                "timestamp": datetime.now().isoformat()
            }
            sensor_history.append(sensor_data.copy())
        
        # SQLite'a kaydet (MQTT bağlı olduğu sürece)
        if mqtt_connected:
            sensor_db.insert_data(sensor_data)
        
    except Exception as e:
        print(f"{Fore.RED}✗ MQTT mesaj hatası: {e}{Style.RESET_ALL}")


def start_mqtt():
    """MQTT client'ı başlat"""
    global mqtt_client
    
    if not MQTT_AVAILABLE:
        return False
    
    try:
        mqtt_config = config.get('mqtt', {})
        broker = mqtt_config.get('broker', DEFAULT_MQTT_BROKER)
        port = mqtt_config.get('port', 1883)
        
        mqtt_client = mqtt.Client(client_id="terminal_app")
        mqtt_client.on_connect = on_mqtt_connect
        mqtt_client.on_message = on_mqtt_message
        
        mqtt_client.connect(broker, port, 60)
        mqtt_client.loop_start()
        
        print(f"{Fore.GREEN}✓ MQTT başlatıldı: {broker}:{port}{Style.RESET_ALL}")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ MQTT başlatma hatası: {e}{Style.RESET_ALL}")
        return False


def stop_mqtt():
    """MQTT client'ı durdur"""
    global mqtt_client, mqtt_connected
    if mqtt_client:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        mqtt_connected = False
        print(f"{Fore.YELLOW}⏹ MQTT durduruldu{Style.RESET_ALL}")


# =============================================================================
# GROQ AI SOHBET
# =============================================================================

def init_groq():
    """Groq client'ı başlat"""
    global groq_client
    
    if not GROQ_AVAILABLE:
        return False
    
    api_key = config.get('groq', {}).get('api_key', '')
    if not api_key:
        print(f"{Fore.YELLOW}⚠ Groq API key ayarlanmamış{Style.RESET_ALL}")
        return False
    
    try:
        groq_client = Groq(api_key=api_key)
        print(f"{Fore.GREEN}✓ Groq AI hazır{Style.RESET_ALL}")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ Groq hatası: {e}{Style.RESET_ALL}")
        return False


def chat_with_ai(message):
    """Groq AI ile sohbet"""
    global groq_client
    
    if not groq_client:
        return "❌ AI bağlantısı yok. Önce API key ayarlayın."
    
    try:
        model = config.get('groq', {}).get('model', 'llama-3.1-8b-instant')
        
        # Sensör verilerini context'e ekle
        with sensor_lock:
            sensor_context = f"""
            Mevcut sensör verileri:
            - Sıcaklık: {sensor_data.get('temperature', 'Bilinmiyor')}°C
            - Nem: {sensor_data.get('humidity', 'Bilinmiyor')}%
            - Basınç: {sensor_data.get('pressure', 'Bilinmiyor')} hPa
            - Işık: {sensor_data.get('lux', 'Bilinmiyor')} lux
            - UV İndeks: {sensor_data.get('uv_index', 'Bilinmiyor')}
            - Drone Eğim: Pitch={sensor_data.get('pitch', 'Bilinmiyor')}° Roll={sensor_data.get('roll', 'Bilinmiyor')}°
            """

        system_prompt = f"""Sen bir tarım uzmanı AI asistanısın.
            Türkçe cevap ver. Kısa ve öz ol.
            {sensor_context}
            """
        
        response = groq_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message}
            ],
            max_tokens=500,
            temperature=0.7
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        return f"❌ AI hatası: {e}"


# =============================================================================
# KAMERA VE YOLO SİSTEMİ
# =============================================================================

class CameraSystem:
    """Multi-thread kamera sistemi - MQTT sensör verileri ile birlikte çalışır"""
    
    def __init__(self):
        self.running = False
        self.stop_event = threading.Event()
        self.frame = None
        self.frame_lock = threading.Lock()
        self.frame_ready = threading.Event()
        self.frame_count = 0
        self.models = {}
        self.results = {}
        self.results_lock = threading.Lock()
        self.fps = 0
        self.threads = []
    
    def load_models(self):
        """YOLO modellerini yükle - Yol destekli"""
        model_list = config.get('models', [])
        
        for model_cfg in model_list:
            if not model_cfg.get('enabled', True):
                continue
            
            model_name = model_cfg.get('name', 'unknown')
            model_path = model_cfg.get('path', model_name)
            
            if model_name not in self.models:
                try:
                    print(f"{Fore.CYAN}→ Model yükleniyor: {model_name} ({model_path}){Style.RESET_ALL}")
                    
                    # Yol kontrolü
                    if not os.path.exists(model_path):
                        print(f"{Fore.YELLOW}⚠ Model dosyası bulunamadı: {model_path}, indiriliyor...{Style.RESET_ALL}")
                    
                    model = YOLO(model_path)
                    
                    # Warmup
                    dummy = np.zeros((416, 416, 3), dtype=np.uint8)
                    model.predict(dummy, verbose=False)
                    
                    self.models[model_name] = model
                    print(f"{Fore.GREEN}✓ Model hazır: {model_name}{Style.RESET_ALL}")
                except Exception as e:
                    print(f"{Fore.RED}✗ Model hatası ({model_name}): {e}{Style.RESET_ALL}")
    
    def capture_worker(self):
        """Frame yakalama thread'i"""
        cam_config = config.get('camera', {})
        source = cam_config.get('source', 0)
        width = cam_config.get('width', 640)
        height = cam_config.get('height', 480)
        
        cap = cv2.VideoCapture(source)
        
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            print(f"{Fore.RED}❌ Kamera açılamadı: {source}{Style.RESET_ALL}")
            self.stop_event.set()
            return
        
        print(f"{Fore.GREEN}✓ Kamera açıldı: {source}{Style.RESET_ALL}")
        
        frame_count = 0
        fps_time = time.time()
        
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Resize
            frame = cv2.resize(frame, (width, height))
            
            with self.frame_lock:
                self.frame = frame
                self.frame_count += 1
            self.frame_ready.set()
            
            # FPS
            frame_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                self.fps = frame_count
                frame_count = 0
                fps_time = now
        
        cap.release()
        print(f"{Fore.YELLOW}⏹ Kamera kapatıldı{Style.RESET_ALL}")
    
    def inference_worker(self, model_name, color):
        """Model inference thread'i"""
        model = self.models.get(model_name)
        if not model:
            return
        
        inf_config = config.get('inference', {})
        inf_w = inf_config.get('width', 416)
        inf_h = inf_config.get('height', 416)
        conf = inf_config.get('confidence', 0.5)
        
        cam_config = config.get('camera', {})
        cam_w = cam_config.get('width', 640)
        cam_h = cam_config.get('height', 480)
        
        scale_x = cam_w / inf_w
        scale_y = cam_h / inf_h
        
        last_frame_id = -1
        inference_count = 0
        fps_time = time.time()
        model_fps = 0
        
        while not self.stop_event.is_set():
            if not self.frame_ready.wait(timeout=0.1):
                continue
            
            with self.frame_lock:
                if self.frame is None:
                    continue
                current_id = self.frame_count
                if current_id == last_frame_id:
                    continue
                frame = self.frame.copy()
                last_frame_id = current_id
            
            # Inference
            inf_frame = cv2.resize(frame, (inf_w, inf_h))
            
            try:
                results = model.predict(inf_frame, conf=conf, verbose=False, max_det=30)
                
                boxes = []
                classes = []
                
                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            cls = int(box.cls[0])
                            conf_val = float(box.conf[0])
                            
                            # Scale coordinates
                            x1 = int(x1 * scale_x)
                            y1 = int(y1 * scale_y)
                            x2 = int(x2 * scale_x)
                            y2 = int(y2 * scale_y)
                            
                            label = f"{model.names[cls]} {conf_val:.2f}"
                            
                            boxes.append({
                                'x1': x1, 'y1': y1,
                                'x2': x2, 'y2': y2,
                                'label': label,
                                'color': color
                            })
                            classes.append(cls)
                
                # FPS
                inference_count += 1
                now = time.time()
                if now - fps_time >= 1.0:
                    model_fps = inference_count
                    inference_count = 0
                    fps_time = now
                
                with self.results_lock:
                    self.results[model_name] = {
                        'boxes': boxes,
                        'classes': classes,
                        'fps': model_fps
                    }
            
            except Exception as e:
                print(f"{Fore.RED}✗ Inference hatası ({model_name}): {e}{Style.RESET_ALL}")
    
    def display_worker(self):
        """Görüntü gösterme thread'i - MQTT sensör verileri ile"""
        window_name = "Tarim Drone - Kamera ve Sensor Verileri"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        cam_config = config.get('camera', {})
        width = cam_config.get('width', 640)
        height = cam_config.get('height', 480)
        
        frame_count = 0
        fps_time = time.time()
        display_fps = 0
        
        while not self.stop_event.is_set():
            if not self.frame_ready.wait(timeout=0.1):
                continue
            
            with self.frame_lock:
                if self.frame is None:
                    continue
                display_frame = self.frame.copy()
            
            with self.results_lock:
                all_results = dict(self.results)
            
            total_det = 0
            
            # Kutuları çiz
            for model_name, result in all_results.items():
                for box in result.get('boxes', []):
                    x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
                    color = box['color']
                    label = box['label']
                    
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(display_frame, (x1, y1-th-10), (x1+tw+5, y1), color, -1)
                    cv2.putText(display_frame, label, (x1+2, y1-5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                    total_det += 1
            
            # FPS
            frame_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                display_fps = frame_count
                frame_count = 0
                fps_time = now
            
            # ===== OVERLAY =====
            # Sol üst: FPS ve model bilgileri
            fps_color = (0, 255, 0) if display_fps >= 25 else (0, 165, 255) if display_fps >= 15 else (0, 0, 255)
            cv2.putText(display_frame, f"FPS: {display_fps}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
            
            y = 55
            for model_name, result in all_results.items():
                model_fps = result.get('fps', 0)
                cv2.putText(display_frame, f"{model_name}: {model_fps} fps", (10, y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y += 20
            
            cv2.putText(display_frame, f"Tespit: {total_det}", (10, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Sağ üst: MQTT Sensör verileri (Canlı)
            with sensor_lock:
                temp = sensor_data.get('temperature')
                hum = sensor_data.get('humidity')
                pres = sensor_data.get('pressure')
                lux = sensor_data.get('lux')
                uvi = sensor_data.get('uv_index')
                pitch = sensor_data.get('pitch')
                roll = sensor_data.get('roll')
            
            sensor_x = width - 220
            # Koyu arka plan
            cv2.rectangle(display_frame, (sensor_x - 10, 5), (width - 5, 160), (0, 0, 0), -1)
            cv2.rectangle(display_frame, (sensor_x - 10, 5), (width - 5, 160), (100, 100, 100), 1)
            
            # MQTT bağlantı durumu
            mqtt_status = f"MQTT: {'ON' if mqtt_connected else 'OFF'}"
            mqtt_color = (0, 255, 0) if mqtt_connected else (0, 0, 255)
            cv2.putText(display_frame, mqtt_status, (sensor_x, 22), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, mqtt_color, 1)
            
            cv2.putText(display_frame, "SENSORLER (Canli)", (sensor_x, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            
            cv2.putText(display_frame, f"Sicaklik: {temp if temp else '--'}C", (sensor_x, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Nem: {hum if hum else '--'}%", (sensor_x, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Basinc: {pres if pres else '--'}hPa", (sensor_x, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Isik: {lux if lux else '--'}lx", (sensor_x, 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(display_frame, f"UV: {uvi if uvi else '--'}", (sensor_x, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Pitch: {pitch if pitch else '--'}", (sensor_x, 135), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            cv2.putText(display_frame, f"Roll: {roll if roll else '--'}", (sensor_x, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Alt: Çıkış bilgisi
            cv2.putText(display_frame, "'Q' ile cikis", (10, height - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            
            cv2.imshow(window_name, display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                self.stop_event.set()
                break
        
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
    
    def start(self):
        """Sistemi başlat"""
        if self.running:
            print(f"{Fore.YELLOW}⚠ Zaten çalışıyor{Style.RESET_ALL}")
            return
        
        self.stop_event.clear()
        self.running = True
        self.frame = None
        self.results = {}
        self.threads = []
        
        # Modelleri yükle
        self.load_models()
        
        if not self.models:
            print(f"{Fore.RED}❌ Hiç model yüklenemedi{Style.RESET_ALL}")
            self.running = False
            return
        
        # Thread'leri başlat
        colors = [(0,255,0), (255,0,0), (0,0,255), (255,255,0), (255,0,255)]
        
        # Capture thread
        t = threading.Thread(target=self.capture_worker, daemon=True)
        t.start()
        self.threads.append(t)
        time.sleep(0.3)
        
        # Model thread'leri
        for i, model_name in enumerate(self.models.keys()):
            color = colors[i % len(colors)]
            t = threading.Thread(target=self.inference_worker, args=(model_name, color), daemon=True)
            t.start()
            self.threads.append(t)
        
        time.sleep(0.5)
        
        # Display (blocking)
        self.display_worker()
        
        # Cleanup
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=2)
        
        self.running = False
        print(f"{Fore.GREEN}✓ Kamera sistemi durduruldu{Style.RESET_ALL}")


# Global kamera sistemi
camera_system = CameraSystem()


# =============================================================================
# TERMINAL MENÜ
# =============================================================================

def clear_screen():
    """Ekranı temizle"""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header():
    """Başlık yazdır"""
    print(f"""
{Fore.GREEN}╔══════════════════════════════════════════════════════════════╗
║         🌾 TARIM DRONE İZLEME SİSTEMİ 🌾                     ║
║                   TÜBİTAK Projesi                            ║
╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
""")


def print_sensor_status():
    """Sensör durumunu göster"""
    with sensor_lock:
        temp = sensor_data.get('temperature')
        hum = sensor_data.get('humidity')
        pres = sensor_data.get('pressure')
        lux = sensor_data.get('lux')
        uvi = sensor_data.get('uv_index')
        pitch = sensor_data.get('pitch')
        roll = sensor_data.get('roll')
        ts = sensor_data.get('timestamp', '-')
    
    mqtt_status = f"{Fore.GREEN}✓ Bağlı{Style.RESET_ALL}" if mqtt_connected else f"{Fore.RED}✗ Bağlı Değil{Style.RESET_ALL}"
    
    print(f"\n{Fore.CYAN}📊 SENSÖR VERİLERİ (MQTT: {mqtt_status}):{Style.RESET_ALL}")
    print(f"   🌡️  Sıcaklık:    {temp if temp else '--'}°C")
    print(f"   💧 Nem:         {hum if hum else '--'}%")
    print(f"   🌀 Basınç:      {pres if pres else '--'} hPa")
    print(f"   ☀️  Işık:        {lux if lux else '--'} lux")
    print(f"   🔆 UV İndeks:   {uvi if uvi else '--'}")
    print(f"   📐 Eğim:        Pitch={pitch if pitch else '--'}° Roll={roll if roll else '--'}°")
    print(f"   🕐 Güncelleme:  {ts}")


def print_menu():
    """Ana menüyü göster"""
    print(f"""
{Fore.YELLOW}═══════════════════════════════════════════════════════════════{Style.RESET_ALL}
  {Fore.GREEN}[1]{Style.RESET_ALL} 📹 Kamera Başlat (OpenCV + MQTT Canlı)
  {Fore.GREEN}[2]{Style.RESET_ALL} ⚙️  Kamera Ayarları
  {Fore.GREEN}[3]{Style.RESET_ALL} 🧠 Model Yönetimi (Yol ile ekle)
  {Fore.GREEN}[4]{Style.RESET_ALL} 📊 Veritabanı İstatistikleri
  {Fore.GREEN}[5]{Style.RESET_ALL} 💾 CSV Export (Tüm veriler)
  {Fore.GREEN}[6]{Style.RESET_ALL} 🤖 AI ile Sohbet (Groq)
  {Fore.GREEN}[7]{Style.RESET_ALL} 🔑 API Key Ayarla
  {Fore.GREEN}[8]{Style.RESET_ALL} 📡 MQTT Ayarları
  {Fore.GREEN}[9]{Style.RESET_ALL} 💾 Ayarları Kaydet
  {Fore.GREEN}[0]{Style.RESET_ALL} 🚪 Çıkış
{Fore.YELLOW}═══════════════════════════════════════════════════════════════{Style.RESET_ALL}
""")


def menu_camera_settings():
    """Kamera ayarları menüsü"""
    clear_screen()
    print(f"\n{Fore.CYAN}⚙️  KAMERA AYARLARI{Style.RESET_ALL}\n")
    
    cam = config.get('camera', {})
    print(f"Mevcut ayarlar:")
    print(f"  Kaynak: {cam.get('source', 0)}")
    print(f"  Çözünürlük: {cam.get('width', 640)}x{cam.get('height', 480)}")
    
    print(f"\n{Fore.YELLOW}[1]{Style.RESET_ALL} Webcam (0)")
    print(f"{Fore.YELLOW}[2]{Style.RESET_ALL} Webcam (1)")
    print(f"{Fore.YELLOW}[3]{Style.RESET_ALL} RTSP URL gir")
    print(f"{Fore.YELLOW}[4]{Style.RESET_ALL} Çözünürlük değiştir")
    print(f"{Fore.YELLOW}[0]{Style.RESET_ALL} Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice == '1':
        config['camera']['source'] = 0
        print(f"{Fore.GREEN}✓ Kaynak: Webcam 0{Style.RESET_ALL}")
    elif choice == '2':
        config['camera']['source'] = 1
        print(f"{Fore.GREEN}✓ Kaynak: Webcam 1{Style.RESET_ALL}")
    elif choice == '3':
        url = input("RTSP URL (örn: rtsp://192.168.1.100:554/stream): ").strip()
        if url.startswith('rtsp://'):
            config['camera']['source'] = url
            print(f"{Fore.GREEN}✓ Kaynak: {url}{Style.RESET_ALL}")
        else:
            print(f"{Fore.RED}✗ Geçersiz URL{Style.RESET_ALL}")
    elif choice == '4':
        try:
            w = int(input("Genişlik (örn: 640): "))
            h = int(input("Yükseklik (örn: 480): "))
            config['camera']['width'] = w
            config['camera']['height'] = h
            print(f"{Fore.GREEN}✓ Çözünürlük: {w}x{h}{Style.RESET_ALL}")
        except:
            print(f"{Fore.RED}✗ Geçersiz değer{Style.RESET_ALL}")
    
    input("\nDevam etmek için Enter...")


def menu_model_management():
    """Model yönetimi menüsü - Yol ile ekleme"""
    clear_screen()
    print(f"\n{Fore.CYAN}🧠 MODEL YÖNETİMİ{Style.RESET_ALL}\n")
    
    models = config.get('models', [])
    print("Aktif modeller:")
    for i, m in enumerate(models, 1):
        status = "✓" if m.get('enabled', True) else "✗"
        print(f"  {i}. [{status}] {m.get('name')} -> {m.get('path')}")
    
    if not models:
        print(f"  {Fore.YELLOW}(Boş){Style.RESET_ALL}")
    
    print(f"\n{Fore.YELLOW}[1]{Style.RESET_ALL} Model ekle (yol ile)")
    print(f"{Fore.YELLOW}[2]{Style.RESET_ALL} Model kaldır")
    print(f"{Fore.YELLOW}[3]{Style.RESET_ALL} Model aktif/pasif")
    print(f"{Fore.YELLOW}[0]{Style.RESET_ALL} Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice == '1':
        print("\nÖrnek yollar:")
        print("  - yolov8n.pt (otomatik indirilir)")
        print("  - models/custom/my_model.pt")
        print("  - /tam/yol/model.pt")
        
        model_path = input("\nModel yolu: ").strip()
        model_name = input("Model adı (boş=dosya adı): ").strip()
        
        if not model_name:
            model_name = os.path.basename(model_path)
        
        if model_path:
            # Aynı isimde model var mı kontrol et
            exists = any(m.get('name') == model_name for m in models)
            if exists:
                print(f"{Fore.YELLOW}⚠ Bu isimde model zaten var{Style.RESET_ALL}")
            else:
                models.append({
                    "name": model_name,
                    "path": model_path,
                    "enabled": True
                })
                config['models'] = models
                print(f"{Fore.GREEN}✓ Eklendi: {model_name} -> {model_path}{Style.RESET_ALL}")
    
    elif choice == '2':
        if models:
            idx = input("Kaldırılacak model numarası: ").strip()
            try:
                idx = int(idx) - 1
                if 0 <= idx < len(models):
                    removed = models.pop(idx)
                    config['models'] = models
                    print(f"{Fore.GREEN}✓ Kaldırıldı: {removed.get('name')}{Style.RESET_ALL}")
            except:
                print(f"{Fore.RED}✗ Geçersiz{Style.RESET_ALL}")
    
    elif choice == '3':
        if models:
            idx = input("Model numarası: ").strip()
            try:
                idx = int(idx) - 1
                if 0 <= idx < len(models):
                    models[idx]['enabled'] = not models[idx].get('enabled', True)
                    status = "aktif" if models[idx]['enabled'] else "pasif"
                    print(f"{Fore.GREEN}✓ {models[idx].get('name')} {status}{Style.RESET_ALL}")
                    config['models'] = models
            except:
                print(f"{Fore.RED}✗ Geçersiz{Style.RESET_ALL}")
    
    input("\nDevam etmek için Enter...")


def menu_database_stats():
    """Veritabanı istatistikleri"""
    clear_screen()
    print(f"\n{Fore.CYAN}📊 VERİTABANI İSTATİSTİKLERİ{Style.RESET_ALL}\n")
    
    stats = sensor_db.get_stats()
    
    print(f"Toplam kayıt: {stats['total']}")
    print(f"İlk kayıt: {stats['first_date']}")
    print(f"Son kayıt: {stats['last_date']}")
    
    print(f"\n{Fore.CYAN}Son 10 kayıt:{Style.RESET_ALL}")
    recent = sensor_db.get_recent_data(10)
    
    if recent:
        for row in recent:
            # row format: (id, timestamp, pitch, roll, temp, hum, pres, lux, uv)
            print(f"  [{row[1][:19]}] T:{row[4]}°C H:{row[5]}% P:{row[6]}hPa")
    else:
        print(f"  {Fore.YELLOW}(Veri yok){Style.RESET_ALL}")
    
    input("\nDevam etmek için Enter...")


def menu_csv_export():
    """CSV export menüsü"""
    clear_screen()
    print(f"\n{Fore.CYAN}💾 CSV EXPORT{Style.RESET_ALL}\n")
    
    stats = sensor_db.get_stats()
    print(f"Toplam kayıt: {stats['total']}")
    
    if stats['total'] == 0:
        print(f"{Fore.YELLOW}⚠ Export edilecek veri yok{Style.RESET_ALL}")
        input("\nDevam etmek için Enter...")
        return
    
    print("\nTüm veriler CSV'ye export edilecek.")
    confirm = input(f"{Fore.YELLOW}Devam? (e/h): {Style.RESET_ALL}").strip().lower()
    
    if confirm == 'e':
        sensor_db.export_to_csv()
    else:
        print(f"{Fore.YELLOW}İptal edildi{Style.RESET_ALL}")
    
    input("\nDevam etmek için Enter...")


def menu_ai_chat():
    """AI sohbet menüsü"""
    clear_screen()
    print(f"\n{Fore.CYAN}🤖 AI SOHBET (Groq - Llama 3.1){Style.RESET_ALL}")
    print(f"{Fore.YELLOW}Çıkmak için 'quit' yazın{Style.RESET_ALL}\n")
    
    if not groq_client:
        print(f"{Fore.RED}❌ Groq bağlantısı yok!{Style.RESET_ALL}")
        print("Önce API key ayarlayın (Menü 7)")
        input("\nDevam etmek için Enter...")
        return
    
    while True:
        user_input = input(f"\n{Fore.GREEN}Sen: {Style.RESET_ALL}").strip()
        
        if user_input.lower() == 'quit':
            break
        
        if not user_input:
            continue
        
        print(f"\n{Fore.CYAN}AI düşünüyor...{Style.RESET_ALL}")
        response = chat_with_ai(user_input)
        print(f"\n{Fore.MAGENTA}🤖 AI: {Style.RESET_ALL}{response}")


def menu_api_key():
    """API key ayarlama"""
    clear_screen()
    print(f"\n{Fore.CYAN}🔑 API KEY AYARLARI{Style.RESET_ALL}\n")
    
    current_key = config.get('groq', {}).get('api_key', '')
    if current_key:
        print(f"Mevcut key: {current_key[:10]}...{current_key[-4:]}")
    else:
        print("Mevcut key: (yok)")
    
    print("\nGroq API key almak için: https://console.groq.com/keys")
    
    key = input("\nYeni API key (boş bırakırsanız değişmez): ").strip()
    
    if key:
        config['groq']['api_key'] = key
        save_config()
        init_groq()
    
    input("\nDevam etmek için Enter...")


def menu_mqtt_settings():
    """MQTT ayarları"""
    clear_screen()
    print(f"\n{Fore.CYAN}📡 MQTT AYARLARI{Style.RESET_ALL}\n")
    
    mqtt_cfg = config.get('mqtt', {})
    print(f"Broker: {mqtt_cfg.get('broker', DEFAULT_MQTT_BROKER)}")
    print(f"Port: {mqtt_cfg.get('port', 1883)}")
    print(f"Topic: {mqtt_cfg.get('topic', 'sensor/data')}")
    print(f"Durum: {'✓ Bağlı' if mqtt_connected else '✗ Bağlı Değil'}")
    
    print(f"\n{Fore.YELLOW}[1]{Style.RESET_ALL} Broker değiştir")
    print(f"{Fore.YELLOW}[2]{Style.RESET_ALL} Port değiştir")
    print(f"{Fore.YELLOW}[3]{Style.RESET_ALL} Topic değiştir")
    print(f"{Fore.YELLOW}[4]{Style.RESET_ALL} MQTT yeniden bağlan")
    print(f"{Fore.YELLOW}[0]{Style.RESET_ALL} Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice == '1':
        broker = input("Broker adresi: ").strip()
        if broker:
            config['mqtt']['broker'] = broker
    elif choice == '2':
        try:
            port = int(input("Port: "))
            config['mqtt']['port'] = port
        except:
            print(f"{Fore.RED}✗ Geçersiz port{Style.RESET_ALL}")
    elif choice == '3':
        topic = input("Topic: ").strip()
        if topic:
            config['mqtt']['topic'] = topic
    elif choice == '4':
        stop_mqtt()
        time.sleep(0.5)
        start_mqtt()
    
    input("\nDevam etmek için Enter...")


def main():
    """Ana fonksiyon"""
    # Başlangıç
    clear_screen()
    print_header()
    print(f"{Fore.CYAN}Sistem başlatılıyor...{Style.RESET_ALL}\n")
    
    # Ayarları yükle
    load_config()
    
    # MQTT başlat
    start_mqtt()
    
    # Groq başlat
    init_groq()
    
    print(f"\n{Fore.GREEN}✓ Sistem hazır!{Style.RESET_ALL}")
    time.sleep(1)
    
    # Ana döngü
    while True:
        clear_screen()
        print_header()
        print_sensor_status()
        print_menu()
        
        choice = input(f"{Fore.GREEN}Seçiminiz: {Style.RESET_ALL}").strip()
        
        if choice == '1':
            print(f"\n{Fore.CYAN}Kamera başlatılıyor...{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}MQTT sensör verileri canlı gösterilecek{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}Kapatmak için pencerede 'Q' tuşuna basın{Style.RESET_ALL}")
            time.sleep(2)
            camera_system.start()
        
        elif choice == '2':
            menu_camera_settings()
        
        elif choice == '3':
            menu_model_management()
        
        elif choice == '4':
            menu_database_stats()
        
        elif choice == '5':
            menu_csv_export()
        
        elif choice == '6':
            menu_ai_chat()
        
        elif choice == '7':
            menu_api_key()
        
        elif choice == '8':
            menu_mqtt_settings()
        
        elif choice == '9':
            save_config()
            input("\nDevam etmek için Enter...")
        
        elif choice == '0':
            print(f"\n{Fore.YELLOW}Çıkılıyor...{Style.RESET_ALL}")
            stop_mqtt()
            sensor_db.close()
            break
        
        else:
            print(f"{Fore.RED}Geçersiz seçim!{Style.RESET_ALL}")
            time.sleep(1)
    
    print(f"\n{Fore.GREEN}Güle güle! 🌾{Style.RESET_ALL}\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Ctrl+C ile çıkıldı{Style.RESET_ALL}")
        stop_mqtt()
        sensor_db.close()
