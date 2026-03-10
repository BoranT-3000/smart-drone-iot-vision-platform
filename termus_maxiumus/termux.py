import os
import sys
import json
import time
import threading
import csv
import sqlite3
from datetime import datetime, timedelta
from collections import deque
from pathlib import Path
import base64

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
DEFAULT_MQTT_BROKER = os.environ.get("MQTT_BROKER", "localhost").strip() or "localhost"

try:
    from colorama import init, Fore, Back, Style
    init()
except ImportError:
    class Fore:
        RED = GREEN = YELLOW = CYAN = MAGENTA = WHITE = RESET = ''
    class Style:
        BRIGHT = RESET_ALL = ''

import cv2
import numpy as np
import pandas as pd

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    print(f"{Fore.RED}❌ ultralytics yüklü değil!{Style.RESET_ALL}")
    YOLO_AVAILABLE = False

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    print(f"{Fore.YELLOW}⚠ paho-mqtt yüklü değil{Style.RESET_ALL}")
    MQTT_AVAILABLE = False

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    print(f"{Fore.YELLOW}⚠ groq yüklü değil{Style.RESET_ALL}")
    GROQ_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    print(f"{Fore.YELLOW}⚠ google-generativeai yüklü değil{Style.RESET_ALL}")
    GEMINI_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    print(f"{Fore.YELLOW}⚠ matplotlib yüklü değil{Style.RESET_ALL}")
    MATPLOTLIB_AVAILABLE = False


# =============================================================================
# DİZİN YAPISI
# =============================================================================

DIRS = {
    'config': 'config',
    'models': 'models',
    'models_custom': 'models/custom',
    'data': 'data',
    'logs': 'logs',
    'charts': 'charts',
    'database': 'database'
}

for dir_name in DIRS.values():
    Path(dir_name).mkdir(parents=True, exist_ok=True)


# =============================================================================
# KAMERA SORUN GIDERME UTILITY
# =============================================================================

def diagnose_camera_issues():
    """Kamera sorunlarını tanı ve rapor et"""
    print(f"\n{Fore.CYAN}🔧 KAMERA SORUN GİDERME RAPORU{Style.RESET_ALL}\n")
    
    issues = []
    
    # 1. OpenCV kontrol
    print(f"{Fore.YELLOW}→ OpenCV bilgileri:${Style.RESET_ALL}")
    print(f"  Versiyon: {cv2.__version__}")
    print(f"  Video Backend: {cv2.getBuildInformation().split('Video I/O:')[1].split('\\n')[0] if 'Video I/O:' in cv2.getBuildInformation() else 'Bilinmiyor'}\n")
    
    # 2. Video cihazları (Linux)
    if os.path.exists('/dev/video0'):
        print(f"{Fore.GREEN}✓ Linux video cihazları bulundu:{Style.RESET_ALL}")
        import subprocess
        try:
            result = subprocess.run(['ls', '-la', '/dev/video*'], capture_output=True, text=True, shell=True)
            for line in result.stdout.split('\n'):
                if line:
                    print(f"  {line}")
        except:
            pass
    else:
        issues.append("❌ /dev/video* cihazları bulunamadı")
        print(f"{Fore.RED}❌ Linux video cihazları bulunamadı{Style.RESET_ALL}\n")
    
    # 3. Kamera erişim testi
    print(f"{Fore.YELLOW}→ Kamera erişim testi:{Style.RESET_ALL}")
    for i in range(3):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                print(f"{Fore.GREEN}✓ Kamera {i}: {w}x{h} ÇALIŞIYOR{Style.RESET_ALL}")
            else:
                print(f"{Fore.YELLOW}⚠ Kamera {i}: Açıldı ama frame alamıyor{Style.RESET_ALL}")
                issues.append(f"Kamera {i} frame alamıyor")
            cap.release()
        else:
            print(f"{Fore.YELLOW}✗ Kamera {i}: Kullanılabilir değil{Style.RESET_ALL}")
    
    print()
    
    # 4. İzin kontrolü (Linux)
    if os.path.exists('/etc/group'):
        import subprocess
        try:
            result = subprocess.run(['groups'], capture_output=True, text=True)
            if 'video' not in result.stdout:
                issues.append("Kullanıcı 'video' grubunda değil")
                print(f"{Fore.YELLOW}⚠ Kullanıcı 'video' grubunda değil{Style.RESET_ALL}")
                print(f"   Düzelt: sudo usermod -a -G video $USER")
            else:
                print(f"{Fore.GREEN}✓ Kullanıcı 'video' grubunda{Style.RESET_ALL}")
        except:
            pass
    
    print()
    
    # 5. Sorun özeti
    if issues:
        print(f"{Fore.RED}📋 TESPİT EDİLEN SORUNLAR:{Style.RESET_ALL}")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print(f"{Fore.GREEN}✓ Kamera sistemi düzgün çalışıyor{Style.RESET_ALL}")
    
    print()


# =============================================================================
# CUSTOM YOLO MODEL MANAGER
# =============================================================================

class CustomModelManager:
    """Kendi YOLO modellerini yönet ve parallel çalıştır"""
    
    CONFIG_FILE = "models/custom_models.json"
    MODEL_DIR = "models/custom/"
    
    def __init__(self):
        Path(self.MODEL_DIR).mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.model_configs = {}
        self.load_configs()
    
    def load_configs(self):
        """Kayıtlı modelleri yükle"""
        if os.path.exists(self.CONFIG_FILE):
            with open(self.CONFIG_FILE, 'r') as f:
                self.model_configs = json.load(f)
            print(f"{Fore.GREEN}✓ {len(self.model_configs)} custom model yüklendi{Style.RESET_ALL}")
        else:
            self.model_configs = {}
            self.save_configs()
    
    def save_configs(self):
        """Modelleri kaydet"""
        with open(self.CONFIG_FILE, 'w') as f:
            json.dump(self.model_configs, f, indent=2, ensure_ascii=False)
    
    def add_model(self, model_path, model_name=None, color=None):
        """Yeni model ekle"""
        if not os.path.exists(model_path):
            print(f"{Fore.RED}✗ Model dosyası bulunamadı: {model_path}{Style.RESET_ALL}")
            return False
        
        if model_name is None:
            model_name = Path(model_path).stem
        
        if color is None:
            color = [
                np.random.randint(0, 256),
                np.random.randint(0, 256),
                np.random.randint(0, 256)
            ]
        
        print(f"{Fore.CYAN}→ Model yükleniyor: {model_name}{Style.RESET_ALL}")
        
        try:
            model = YOLO(model_path)
            dummy = np.zeros((416, 416, 3), dtype=np.uint8)
            model.predict(dummy, verbose=False)
            
            config = {
                'name': model_name,
                'path': model_path,
                'color': color,
                'enabled': True,
                'added_date': datetime.now().isoformat(),
                'confidence': 0.5,
                'iou': 0.45
            }
            
            self.model_configs[model_name] = config
            self.models[model_name] = model
            self.save_configs()
            
            print(f"{Fore.GREEN}✓ Model eklendi: {model_name}{Style.RESET_ALL}")
            return True
            
        except Exception as e:
            print(f"{Fore.RED}✗ Model yükleme hatası: {e}{Style.RESET_ALL}")
            return False
    
    def load_model(self, model_name):
        """Modeli bellekten yükle"""
        if model_name not in self.model_configs:
            return None
        
        if model_name in self.models:
            return self.models[model_name]
        
        config = self.model_configs[model_name]
        try:
            model = YOLO(config['path'])
            self.models[model_name] = model
            return model
        except Exception as e:
            print(f"{Fore.RED}✗ Model yükleme hatası: {e}{Style.RESET_ALL}")
            return None
    
    def list_models(self):
        """Tüm modelleri listele"""
        print(f"\n{Fore.CYAN}📦 Kayıtlı YOLO Modelleri:{Style.RESET_ALL}")
        
        if not self.model_configs:
            print(f"{Fore.YELLOW}  (Boş){Style.RESET_ALL}")
            return
        
        for i, (name, config) in enumerate(self.model_configs.items(), 1):
            status = "✅" if config['enabled'] else "❌"
            print(f"  {i}. {status} {name}")
            print(f"     Path: {config['path']}")
            print(f"     Confidence: {config['confidence']}")
    
    def remove_model(self, model_name):
        """Modeli sil"""
        if model_name not in self.model_configs:
            print(f"{Fore.RED}✗ Model bulunamadı{Style.RESET_ALL}")
            return False
        
        del self.model_configs[model_name]
        if model_name in self.models:
            del self.models[model_name]
        
        self.save_configs()
        print(f"{Fore.GREEN}✓ Model silindi: {model_name}{Style.RESET_ALL}")
        return True
    
    def update_settings(self, model_name, confidence=None, iou=None):
        """Model ayarlarını güncelle"""
        if model_name not in self.model_configs:
            return False
        
        if confidence is not None:
            self.model_configs[model_name]['confidence'] = confidence
        if iou is not None:
            self.model_configs[model_name]['iou'] = iou
        
        self.save_configs()
        print(f"{Fore.GREEN}✓ Ayarlar güncellendi{Style.RESET_ALL}")
        return True
    
    def get_enabled_models(self):
        """Etkin modelleri getir"""
        return {
            name: config for name, config in self.model_configs.items()
            if config['enabled']
        }
    
    def toggle_model(self, model_name):
        """Modeli etkin/devre dışı bırak"""
        if model_name not in self.model_configs:
            return False
        
        self.model_configs[model_name]['enabled'] = \
            not self.model_configs[model_name]['enabled']
        
        status = "etkinleştirildi" if self.model_configs[model_name]['enabled'] else "devre dışı"
        print(f"{Fore.GREEN}✓ {model_name} {status}{Style.RESET_ALL}")
        
        self.save_configs()
        return True


# =============================================================================
# CAMERA SOURCE MANAGER
# =============================================================================

class CameraSourceManager:
    """Kamera kaynak yöneticisi - RTSP ve Lokal kameralar"""

    CONFIG_FILE = "config/camera_sources.json"

    def __init__(self):
        self.sources = {}
        self.load_sources()

    def load_sources(self):
        """Kayıtlı kamera kaynaklarını yükle"""
        if os.path.exists(self.CONFIG_FILE):
            with open(self.CONFIG_FILE, 'r') as f:
                self.sources = json.load(f)
            print(f"{Fore.GREEN}✓ {len(self.sources)} kamera kaynağı yüklendi{Style.RESET_ALL}")
        else:
            self.sources = {}
            self.save_sources()

    def save_sources(self):
        """Kamera kaynaklarını kaydet"""
        with open(self.CONFIG_FILE, 'w') as f:
            json.dump(self.sources, f, indent=2, ensure_ascii=False)

    def add_source(self, name, source_type, source_path, fps=30):
        """Yeni kamera kaynağı ekle

        Args:
            name: Kamera adı
            source_type: 'rtsp' veya 'local'
            source_path: RTSP URL veya lokal kamera ID (örn: 0, 1)
            fps: Hedef FPS
        """
        if name in self.sources:
            print(f"{Fore.YELLOW}⚠ '{name}' zaten mevcut, güncelleniyor...{Style.RESET_ALL}")

        self.sources[name] = {
            'name': name,
            'type': source_type,
            'path': source_path,
            'fps': fps,
            'enabled': True,
            'added_date': datetime.now().isoformat()
        }

        self.save_sources()
        print(f"{Fore.GREEN}✓ Kamera kaynağı eklendi: {name}{Style.RESET_ALL}")
        return True

    def remove_source(self, name):
        """Kamera kaynağını kaldır"""
        if name not in self.sources:
            print(f"{Fore.RED}✗ Kamera kaynağı bulunamadı{Style.RESET_ALL}")
            return False

        del self.sources[name]
        self.save_sources()
        print(f"{Fore.GREEN}✓ Kamera kaynağı silindi: {name}{Style.RESET_ALL}")
        return True

    def list_sources(self):
        """Tüm kamera kaynaklarını listele"""
        print(f"\n{Fore.CYAN}📹 Kayıtlı Kamera Kaynakları:{Style.RESET_ALL}")

        if not self.sources:
            print(f"{Fore.YELLOW}  (Boş){Style.RESET_ALL}")
            return

        for i, (name, config) in enumerate(self.sources.items(), 1):
            status = "✅" if config['enabled'] else "❌"
            type_icon = "🌐" if config['type'] == 'rtsp' else "📷"
            print(f"  {i}. {status} {type_icon} {name}")
            print(f"     Type: {config['type']} | Path: {config['path']}")
            print(f"     FPS: {config['fps']}")

    def toggle_source(self, name):
        """Kamera kaynağını etkin/devre dışı bırak"""
        if name not in self.sources:
            return False

        self.sources[name]['enabled'] = not self.sources[name]['enabled']
        status = "etkinleştirildi" if self.sources[name]['enabled'] else "devre dışı"
        print(f"{Fore.GREEN}✓ {name} {status}{Style.RESET_ALL}")

        self.save_sources()
        return True

    def get_source(self, name):
        """Kamera kaynağını getir"""
        return self.sources.get(name)

    def get_enabled_sources(self):
        """Etkin kamera kaynaklarını getir"""
        return {
            name: config for name, config in self.sources.items()
            if config['enabled']
        }

    def test_source(self, name):
        """Kamera kaynağını test et"""
        if name not in self.sources:
            print(f"{Fore.RED}✗ Kamera kaynağı bulunamadı{Style.RESET_ALL}")
            return False

        config = self.sources[name]
        source_path = config['path']

        # RTSP için string, lokal için int
        if config['type'] == 'local':
            try:
                source_path = int(source_path)
            except:
                pass

        print(f"{Fore.CYAN}→ Kamera kaynağı test ediliyor: {name}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  Type: {config['type']} | Source: {source_path}{Style.RESET_ALL}")

        try:
            # Kamerayı aç
            cap = cv2.VideoCapture(source_path)
            
            # Açılma kontrolü
            if not cap.isOpened():
                print(f"{Fore.RED}✗ Kamera açılamadı!{Style.RESET_ALL}")
                print(f"{Fore.YELLOW}  ℹ Olası nedenleri:{Style.RESET_ALL}")
                print(f"    - Kamera cihazı kapalı veya kullanımda")
                print(f"    - Yanlış kamera ID (0, 1, 2 vs.)")
                print(f"    - Linux'ta: /dev/video* dosyaları eksik")
                print(f"    - İzin sorunu: 'sudo usermod -a -G video $USER'")
                print(f"    - RTSP URL'i yanlış veya sunucu açık değil")
                return False
            
            # Frame alma (timeout ile)
            print(f"{Fore.CYAN}  📸 Frame alınıyor...{Style.RESET_ALL}")
            ret, frame = cap.read()
            
            if not ret:
                cap.release()
                print(f"{Fore.RED}✗ Frame okunamadı!{Style.RESET_ALL}")
                print(f"{Fore.YELLOW}  ℹ Olası nedenleri:{Style.RESET_ALL}")
                print(f"    - Kamera doğru şekilde bağlanmamış")
                print(f"    - RTSP stream zaman aşımına uğradı")
                print(f"    - Kamera firmware problemi")
                return False
            
            # Başarı
            h, w = frame.shape[:2]
            print(f"{Fore.GREEN}✓ Kamera kaynağı çalışıyor!{Style.RESET_ALL}")
            print(f"{Fore.GREEN}  Çözünürlük: {w}x{h} px{Style.RESET_ALL}")
            cap.release()
            return True
            
        except Exception as e:
            print(f"{Fore.RED}✗ Hata oluştu: {e}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}  ℹ OpenCV bağlantı hatası{Style.RESET_ALL}")
            return False


# =============================================================================
# PARALLEL INFERENCE SYSTEM
# =============================================================================

class ParallelYOLOInference:
    """Birden fazla YOLO modelini parallel olarak çalıştır"""

    def __init__(self, model_manager, db=None, mqtt_manager=None):
        self.manager = model_manager
        self.db = db
        self.mqtt_manager = mqtt_manager

        self.frame = None
        self.frame_lock = threading.Lock()
        self.frame_count = 0

        self.results = {}
        self.results_lock = threading.Lock()

        self.fps_display = 0
        self.fps_models = {}

        self.running = False
        self.threads = []
        self.stop_event = threading.Event()

        self.save_detections_to_db = True

    def capture_worker(self, source=0):
        """Frame yakalama"""
        print(f"{Fore.CYAN}→ Kamera açılıyor: {source}{Style.RESET_ALL}")
        
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"{Fore.RED}❌ Kamera açılamadı!{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}  Sorun giderme:{Style.RESET_ALL}")
            print(f"    1. Linux'ta: ls -la /dev/video*")
            print(f"    2. İzin: sudo usermod -a -G video $USER")
            print(f"    3. Cihaz bağlantısı kontrol edin")
            print(f"    4. Başka program tarafından kullanılmıyor mu?")
            self.running = False
            return
        
        # Kamera özelliklerini ayarla
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Düşük latency
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"{Fore.GREEN}✓ Kamera açıldı{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  Çözünürlük: {actual_width}x{actual_height}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  FPS: {actual_fps:.1f}{Style.RESET_ALL}")
        
        frame_count = 0
        fps_time = time.time()
        failed_frames = 0
        
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                failed_frames += 1
                if failed_frames > 30:
                    print(f"{Fore.RED}✗ 30+ frame başarısız - kamera kesildi{Style.RESET_ALL}")
                    break
                time.sleep(0.01)
                continue
            
            failed_frames = 0  # Başarılı frame, sayıcı sıfırla
            
            with self.frame_lock:
                self.frame = frame
                self.frame_count += 1
            
            frame_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                self.fps_display = frame_count
                frame_count = 0
                fps_time = now
        
        cap.release()
        print(f"{Fore.YELLOW}⏹ Kamera kapatıldı{Style.RESET_ALL}")
    
    def inference_worker(self, model_name, model, confidence, iou):
        """Tek bir model için inference"""
        last_frame_id = -1
        inference_count = 0
        fps_time = time.time()
        model_fps = 0

        while not self.stop_event.is_set():
            with self.frame_lock:
                if self.frame is None or self.frame_count == last_frame_id:
                    time.sleep(0.01)
                    continue

                frame = self.frame.copy()
                last_frame_id = self.frame_count

            try:
                results = model.predict(
                    frame,
                    conf=confidence,
                    iou=iou,
                    verbose=False,
                    max_det=30
                )

                detections = []
                timestamp = datetime.now().isoformat()

                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            cls = int(box.cls[0])
                            conf = float(box.conf[0])
                            name = model.names[cls]

                            det = {
                                'x1': x1, 'y1': y1,
                                'x2': x2, 'y2': y2,
                                'class': name,
                                'conf': conf
                            }
                            detections.append(det)

                            # DB'ye kaydet
                            if self.save_detections_to_db and self.db:
                                try:
                                    conn = sqlite3.connect(self.db.db_path)
                                    c = conn.cursor()
                                    c.execute('''INSERT INTO detections
                                        (timestamp, model_name, class_name, confidence,
                                         bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                                        (timestamp, model_name, name, conf, x1, y1, x2, y2))
                                    conn.commit()
                                    conn.close()
                                except Exception as db_err:
                                    pass  # Sessizce hatayı geç

                with self.results_lock:
                    self.results[model_name] = detections

                inference_count += 1
                now = time.time()
                if now - fps_time >= 1.0:
                    model_fps = inference_count
                    self.fps_models[model_name] = model_fps
                    inference_count = 0
                    fps_time = now

            except Exception as e:
                print(f"{Fore.RED}✗ Inference hatası: {e}{Style.RESET_ALL}")
    
    def display_worker(self, model_colors):
        """Sonuçları göster"""
        window_name = "🌾 YOLO Inference - Parallel Processing"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while not self.stop_event.is_set():
            with self.frame_lock:
                if self.frame is None:
                    time.sleep(0.01)
                    continue
                display_frame = self.frame.copy()

            with self.results_lock:
                all_results = dict(self.results)

            total_detections = 0
            for model_name, detections in all_results.items():
                color = tuple(model_colors.get(model_name, [0, 255, 0]))

                for det in detections:
                    x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
                    label = f"{det['class']} {det['conf']:.2f}"

                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(display_frame, (x1, y1-th-10), (x1+tw+5, y1), color, -1)
                    cv2.putText(display_frame, label, (x1+2, y1-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                    total_detections += 1

            fps_color = (0, 255, 0) if self.fps_display >= 25 else (0, 165, 255) if self.fps_display >= 15 else (0, 0, 255)
            cv2.putText(display_frame, f"FPS: {self.fps_display}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)

            y = 55
            for model_name, fps in self.fps_models.items():
                cv2.putText(display_frame, f"{model_name}: {fps} fps", (10, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y += 20

            cv2.putText(display_frame, f"Total: {total_detections} detections", (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y += 25

            # MQTT Sensör Verilerini Göster
            if self.mqtt_manager and self.mqtt_manager.connected:
                with self.mqtt_manager.lock:
                    temp = self.mqtt_manager.sensor_data.get('temperature', '--')
                    hum = self.mqtt_manager.sensor_data.get('humidity', '--')
                    pres = self.mqtt_manager.sensor_data.get('pressure', '--')

                cv2.putText(display_frame, f"MQTT: T:{temp}C H:{hum}% P:{pres}hPa", (10, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 255, 100), 1)
                y += 20

            cv2.putText(display_frame, "'Q' ile cikis", (10, display_frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                self.stop_event.set()
                break

        cv2.destroyAllWindows()
    
    def start(self, source=0):
        """Parallel inference başlat"""
        enabled_models = self.manager.get_enabled_models()
        
        if not enabled_models:
            print(f"{Fore.RED}❌ Etkin model yok!{Style.RESET_ALL}")
            return
        
        print(f"{Fore.GREEN}✓ {len(enabled_models)} model çalışacak{Style.RESET_ALL}")
        print(f"{Fore.CYAN}→ Kaynak: {source}{Style.RESET_ALL}\n")
        
        self.stop_event.clear()
        self.running = True
        self.threads = []
        
        # Kamera thread'ini başlat
        t = threading.Thread(target=self.capture_worker, args=(source,), daemon=True)
        t.start()
        self.threads.append(t)
        
        # Kameranın başlamasını bekle
        time.sleep(0.5)
        
        if self.frame is None:
            print(f"{Fore.RED}✗ Kamera frame alamıyor - inference iptal edildi{Style.RESET_ALL}")
            self.stop_event.set()
            self.running = False
            return
        
        print(f"{Fore.GREEN}✓ Kamera başarıyla başlatıldı{Style.RESET_ALL}\n")
        
        model_colors = {
            name: config['color']
            for name, config in enabled_models.items()
        }
        
        # Model thread'lerini başlat
        for model_name, config in enabled_models.items():
            model = self.manager.load_model(model_name)
            if model is None:
                print(f"{Fore.YELLOW}⚠ Model yükelenemiyor: {model_name}{Style.RESET_ALL}")
                continue
            
            t = threading.Thread(
                target=self.inference_worker,
                args=(model_name, model, config['confidence'], config['iou']),
                daemon=True
            )
            t.start()
            self.threads.append(t)
        
        print(f"{Fore.GREEN}✓ Tüm modeller başlatıldı - 'Q' veya ESC ile durdur{Style.RESET_ALL}\n")
        
        time.sleep(0.3)
        self.display_worker(model_colors)
        
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=2)
        
        self.running = False
        print(f"{Fore.GREEN}✓ Inference durduruldu{Style.RESET_ALL}")


# =============================================================================
# SENSOR DATABASE
# =============================================================================

class SensorDatabase:
    """SQLite veritabanı yöneticisi"""
    
    def __init__(self, db_path="database/sensor_data.db"):
        self.db_path = db_path
        self.init_db()
    
    def init_db(self):
        """Veritabanını başlat"""
        try:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            c.execute('''CREATE TABLE IF NOT EXISTS sensor_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                temperature REAL,
                humidity REAL,
                pressure REAL,
                lux REAL,
                uv_index REAL,
                pitch REAL,
                roll REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )''')
            
            c.execute('''CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_name TEXT,
                class_name TEXT,
                confidence REAL,
                bbox_x1 INTEGER,
                bbox_y1 INTEGER,
                bbox_x2 INTEGER,
                bbox_y2 INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )''')
            
            c.execute('''CREATE TABLE IF NOT EXISTS ai_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_type TEXT,
                user_input TEXT,
                ai_response TEXT,
                processing_time REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )''')
            
            c.execute('''CREATE TABLE IF NOT EXISTS statistics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                metric_name TEXT,
                metric_value REAL,
                period TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )''')
            
            conn.commit()
            conn.close()
            print(f"{Fore.GREEN}✓ Veritabanı hazırlandı{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.RED}✗ Veritabanı hatası: {e}{Style.RESET_ALL}")
    
    def insert_sensor_data(self, data):
        """Sensör verisini kaydet"""
        try:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            c.execute('''INSERT INTO sensor_readings 
                (timestamp, temperature, humidity, pressure, lux, uv_index, pitch, roll)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                (data.get('timestamp', datetime.now().isoformat()),
                 data.get('temperature'),
                 data.get('humidity'),
                 data.get('pressure'),
                 data.get('lux'),
                 data.get('uv_index'),
                 data.get('pitch'),
                 data.get('roll')))
            
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"{Fore.RED}✗ Sensor kayıt hatası: {e}{Style.RESET_ALL}")
    
    def get_sensor_data_range(self, hours=24):
        """Belirli zaman aralığındaki sensör verilerini al"""
        try:
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql_query(
                '''SELECT * FROM sensor_readings 
                   WHERE created_at > datetime('now', '-' || ? || ' hours')
                   ORDER BY timestamp''',
                conn,
                params=(hours,)
            )
            conn.close()
            return df
        except Exception as e:
            print(f"{Fore.RED}✗ Veri sorgulama hatası: {e}{Style.RESET_ALL}")
            return pd.DataFrame()
    
    def get_statistics(self, hours=24):
        """İstatistik al"""
        try:
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql_query(
                '''SELECT * FROM sensor_readings 
                   WHERE created_at > datetime('now', '-' || ? || ' hours')''',
                conn,
                params=(hours,)
            )
            conn.close()
            
            if df.empty:
                return {}
            
            stats = {
                'temperature': {
                    'min': df['temperature'].min(),
                    'max': df['temperature'].max(),
                    'mean': df['temperature'].mean(),
                    'std': df['temperature'].std()
                },
                'humidity': {
                    'min': df['humidity'].min(),
                    'max': df['humidity'].max(),
                    'mean': df['humidity'].mean()
                },
                'pressure': {
                    'min': df['pressure'].min(),
                    'max': df['pressure'].max(),
                    'mean': df['pressure'].mean()
                }
            }
            return stats
        except Exception as e:
            print(f"{Fore.RED}✗ İstatistik hatası: {e}{Style.RESET_ALL}")
            return {}
    
    def export_to_json(self, output_file, hours=24):
        """Verileri JSON olarak dışa aktar"""
        try:
            df = self.get_sensor_data_range(hours)
            
            export_data = {
                "export_info": {
                    "timestamp": datetime.now().isoformat(),
                    "database": self.db_path,
                    "period_hours": hours,
                    "total_records": len(df)
                },
                "statistics": self.get_statistics(hours),
                "data": json.loads(df.to_json(orient='records', date_format='iso'))
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            print(f"{Fore.GREEN}✓ JSON Dışa Aktarıldı: {output_file}{Style.RESET_ALL}")
            return output_file
        except Exception as e:
            print(f"{Fore.RED}✗ JSON export hatası: {e}{Style.RESET_ALL}")
            return None
    
    def export_to_csv(self, output_file=None, hours=24):
        """Verileri CSV olarak dışa aktar"""
        if not output_file:
            output_file = f"data/export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        try:
            df = self.get_sensor_data_range(hours)
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"{Fore.GREEN}✓ CSV Dışa Aktarıldı: {output_file}{Style.RESET_ALL}")
            return output_file
        except Exception as e:
            print(f"{Fore.RED}✗ CSV export hatası: {e}{Style.RESET_ALL}")
            return None


# =============================================================================
# DATA VISUALIZER
# =============================================================================

class DataVisualizer:
    """Veri görselleştirme sistemi"""
    
    def __init__(self, db):
        self.db = db
        self.chart_dir = DIRS['charts']
    
    def plot_temperature_humidity(self, hours=24, output_file=None):
        """Sıcaklık ve nem grafiği"""
        if not MATPLOTLIB_AVAILABLE:
            print(f"{Fore.YELLOW}⚠ Matplotlib yüklü değil{Style.RESET_ALL}")
            return None
        
        df = self.db.get_sensor_data_range(hours)
        if df.empty:
            print(f"{Fore.YELLOW}⚠ Veri yok{Style.RESET_ALL}")
            return None
        
        if output_file is None:
            output_file = f"{self.chart_dir}/temp_humidity_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
            
            ax1.plot(df['timestamp'], df['temperature'], 'r-', linewidth=2, label='Sıcaklık')
            ax1.set_ylabel('Sıcaklık (°C)', fontsize=12)
            ax1.set_title('Sıcaklık Değişimi', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            ax2.plot(df['timestamp'], df['humidity'], 'b-', linewidth=2, label='Nem')
            ax2.set_ylabel('Nem (%)', fontsize=12)
            ax2.set_xlabel('Zaman', fontsize=12)
            ax2.set_title('Nem Değişimi', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            plt.tight_layout()
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"{Fore.GREEN}✓ Grafik kaydedildi: {output_file}{Style.RESET_ALL}")
            return output_file
        except Exception as e:
            print(f"{Fore.RED}✗ Grafik oluşturma hatası: {e}{Style.RESET_ALL}")
            return None
    
    def plot_pressure_lux(self, hours=24, output_file=None):
        """Basınç ve ışık grafiği"""
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        df = self.db.get_sensor_data_range(hours)
        if df.empty:
            return None
        
        if output_file is None:
            output_file = f"{self.chart_dir}/pressure_lux_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
            
            ax1.plot(df['timestamp'], df['pressure'], 'g-', linewidth=2)
            ax1.set_ylabel('Basınç (hPa)', fontsize=12)
            ax1.set_title('Barometrik Basınç', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(df['timestamp'], df['lux'], 'orange', linewidth=2)
            ax2.set_ylabel('Işık (lux)', fontsize=12)
            ax2.set_xlabel('Zaman', fontsize=12)
            ax2.set_title('Işık Şiddeti', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            plt.close()
            
            return output_file
        except Exception as e:
            print(f"{Fore.RED}✗ Grafik hatası: {e}{Style.RESET_ALL}")
            return None
    
    def generate_statistics_report(self, hours=24):
        """İstatistik raporu oluştur"""
        stats = self.db.get_statistics(hours)
        
        print(f"\n{Fore.CYAN}📊 İSTATİSTİK RAPORU ({hours} saat){Style.RESET_ALL}")
        print("=" * 60)
        
        if 'temperature' in stats:
            t = stats['temperature']
            print(f"{Fore.YELLOW}Sıcaklık:{Style.RESET_ALL}")
            print(f"  Min: {t['min']:.2f}°C | Max: {t['max']:.2f}°C | Ort: {t['mean']:.2f}°C")
        
        if 'humidity' in stats:
            h = stats['humidity']
            print(f"{Fore.YELLOW}Nem:{Style.RESET_ALL}")
            print(f"  Min: {h['min']:.2f}% | Max: {h['max']:.2f}% | Ort: {h['mean']:.2f}%")
        
        print("=" * 60)


# =============================================================================
# MQTT MANAGER
# =============================================================================

class MQTTManager:
    """MQTT yöneticisi"""
    
    def __init__(self, db):
        self.db = db
        self.client = None
        self.connected = False
        self.sensor_data = {}
        self.lock = threading.Lock()
    
    def start(self, broker=DEFAULT_MQTT_BROKER, port=1883, topic='sensor/data'):
        """MQTT bağlantısını başlat"""
        if not MQTT_AVAILABLE:
            return False
        
        try:
            self.client = mqtt.Client(client_id="terminal_app_v2")
            self.client.on_connect = self._on_connect
            self.client.on_message = self._on_message
            self.client.user_data_set({'db': self.db, 'topic': topic})
            
            self.client.connect(broker, port, 60)
            self.client.loop_start()
            
            print(f"{Fore.GREEN}✓ MQTT başlatıldı: {broker}:{port}{Style.RESET_ALL}")
            return True
        except Exception as e:
            print(f"{Fore.RED}✗ MQTT hatası: {e}{Style.RESET_ALL}")
            return False
    
    def stop(self):
        """MQTT'yi durdur"""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            print(f"{Fore.YELLOW}⏹ MQTT durduruldu{Style.RESET_ALL}")
    
    def _on_connect(self, client, userdata, flags, rc):
        """Bağlantı callback"""
        if rc == 0:
            topic = userdata.get('topic', 'sensor/data')
            client.subscribe(topic)
            self.connected = True
            print(f"{Fore.GREEN}✓ MQTT bağlandı{Style.RESET_ALL}")
        else:
            print(f"{Fore.RED}✗ MQTT bağlantı hatası: {rc}{Style.RESET_ALL}")
    
    def _on_message(self, client, userdata, msg):
        """Mesaj callback"""
        try:
            payload = json.loads(msg.payload.decode())
            
            with self.lock:
                self.sensor_data = {
                    "temperature": payload.get('temperature'),
                    "humidity": payload.get('humidity'),
                    "pressure": payload.get('pressure'),
                    "lux": payload.get('lux'),
                    "uv_index": payload.get('uv_index'),
                    "pitch": payload.get('pitch'),
                    "roll": payload.get('roll'),
                    "timestamp": datetime.now().isoformat()
                }
            
            userdata['db'].insert_sensor_data(self.sensor_data)
        except Exception as e:
            print(f"{Fore.RED}✗ MQTT mesaj hatası: {e}{Style.RESET_ALL}")


# =============================================================================
# GROQ AI MANAGER
# =============================================================================

class GroqAIManager:
    """Groq AI yöneticisi"""
    
    def __init__(self, api_key="", db=None):
        self.api_key = api_key
        self.db = db
        self.client = None
        
        if GROQ_AVAILABLE and self.api_key:
            try:
                self.client = Groq(api_key=self.api_key)
                print(f"{Fore.GREEN}✓ Groq AI hazır{Style.RESET_ALL}")
            except Exception as e:
                print(f"{Fore.RED}✗ Groq hatası: {e}{Style.RESET_ALL}")
    
    def chat(self, message):
        """AI ile sohbet"""
        if not self.client:
            return "❌ Groq bağlantısı yok"
        
        try:
            sensor_context = ""
            if self.db:
                stats = self.db.get_statistics(1)
                if stats:
                    sensor_context = f"""
                    Son 1 saatteki sensör verileri:
                    - Sıcaklık Ort: {stats.get('temperature', {}).get('mean', 0):.1f}°C
                    - Nem Ort: {stats.get('humidity', {}).get('mean', 0):.1f}%
                    - Basınç: {stats.get('pressure', {}).get('mean', 0):.1f} hPa
                    """
            
            system_prompt = f"""
            Sen bir tarım teknolojisi uzmanısın.
            Türkçe cevap ver, kısa ve pratik ol.
            {sensor_context}
            """
            
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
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
# GEMINI VISION ANALYZER
# =============================================================================

class GeminiVisionAnalyzer:
    """Google Gemini Vision API"""
    
    def __init__(self, api_key="", db=None):
        self.api_key = api_key or ""
        self.db = db
        self.available = False
        
        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel('gemini-2.0-flash')
                self.vision_model = genai.GenerativeModel('gemini-2.0-flash')
                self.available = True
                print(f"{Fore.GREEN}✓ Gemini Vision hazır{Style.RESET_ALL}")
            except Exception as e:
                print(f"{Fore.RED}✗ Gemini hatası: {e}{Style.RESET_ALL}")
    
    def analyze_frame(self, frame):
        """Frame'i analiz et"""
        if not self.available:
            return "❌ Gemini Vision hazır değil"
        
        try:
            is_success, buffer = cv2.imencode('.jpg', frame)
            if not is_success:
                return "Görüntü işleme hatası"
            
            image_bytes = base64.standard_b64encode(buffer).decode()
            
            prompt = """
            Tarım üretimini izleyen bir drone tarafından çekilen bu görüntüyü analiz et:
            
            1. Görüntüde gördüğün bitki/ürün türünü belirle
            2. Bitkinin sağlık durumunu değerlendir (zayıf/normal/iyi)
            3. Görünen hastalık veya zararlı işaretleri belirle
            4. Tavsiye edilen işlemleri öner
            
            Cevap kısa ve yapılandırılı olsun.
            """
            
            response = self.vision_model.generate_content([
                {'mime_type': 'image/jpeg', 'data': image_bytes},
                prompt
            ])
            
            return response.text
        except Exception as e:
            return f"❌ Analiz hatası: {e}"



# =============================================================================
# GeminiChatManager ANALYZER
# =============================================================================

class GeminiChatManager:
    """Google Gemini Text Chat Manager"""

    def __init__(self, api_key="", db=None, model_name="gemini-2.0-flash"):
        self.api_key = api_key
        self.db = db
        self.model_name = model_name
        self.available = False

        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(self.model_name)
                self.available = True
                print(f"{Fore.GREEN}✓ Gemini Chat hazır ({self.model_name}){Style.RESET_ALL}")
            except Exception as e:
                print(f"{Fore.RED}✗ Gemini Chat hatası: {e}{Style.RESET_ALL}")

    def chat(self, message):
        if not self.available:
            return "❌ Gemini Chat hazır değil"

        try:
            sensor_context = ""
            if self.db:
                stats = self.db.get_statistics(1)
                if stats:
                    sensor_context = f"""
                    Son 1 saat sensör özeti:
                    - Sıcaklık: {stats.get('temperature', {}).get('mean', 0):.1f}°C
                    - Nem: {stats.get('humidity', {}).get('mean', 0):.1f}%
                    """

            prompt = f"""
            Sen bir tarım teknolojileri uzmanısın.
            Türkçe cevap ver.
            Kısa, net ve uygulanabilir öneriler sun.

            {sensor_context}

            Kullanıcı sorusu:
            {message}
            """

            response = self.model.generate_content(prompt)
            return response.text

        except Exception as e:
            return f"❌ Gemini Chat hatası: {e}"



# =============================================================================
# TERMINAL MENU
# =============================================================================

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    print(f"""
{Fore.GREEN}╔════════════════════════════════════════════════════════╗
            ║   🌾 TARIM DRONE İZLEME SİSTEMİ v2.0 MERGED            ║
            ╚════════════════════════════════════════════════════════╝{Style.RESET_ALL}
""")

def print_sensor_status(mqtt_manager):
    """Sensör durumunu göster"""
    with mqtt_manager.lock:
        temp = mqtt_manager.sensor_data.get('temperature', '--')
        hum = mqtt_manager.sensor_data.get('humidity', '--')
        pres = mqtt_manager.sensor_data.get('pressure', '--')
    
    print(f"\n{Fore.CYAN}📊 SENSÖR VERİLERİ:{Style.RESET_ALL}")
    print(f"   🌡️  Sıcaklık: {temp}°C | 💧 Nem: {hum}% | 🌀 Basınç: {pres} hPa")

def menu_add_custom_model(manager):
    """Custom model ekleme"""
    clear_screen()
    print_header()
    
    print(f"{Fore.CYAN}📥 CUSTOM MODEL EKLEME{Style.RESET_ALL}\n")
    
    model_path = input("Model yolu (ör: /path/to/best.pt): ").strip()
    
    if not model_path:
        return
    
    model_name = input("Model adı (boş = dosya adı): ").strip()
    
    r = input("Renk R (0-255, boş = random): ").strip()
    g = input("Renk G (0-255, boş = random): ").strip()
    b = input("Renk B (0-255, boş = random): ").strip()
    
    color = None
    if r and g and b:
        try:
            color = [int(b), int(g), int(r)]
        except:
            color = None
    
    manager.add_model(
        model_path,
        model_name if model_name else None,
        color
    )
    
    input("\nDevam etmek için Enter...")

def menu_list_custom_models(manager):
    """Modelleri listele"""
    clear_screen()
    print_header()
    manager.list_models()
    input("Devam etmek için Enter...")

def menu_remove_custom_model(manager):
    """Model silme"""
    clear_screen()
    print_header()
    manager.list_models()
    
    model_name = input(f"\n{Fore.GREEN}Silinecek model adı: {Style.RESET_ALL}").strip()
    
    if model_name:
        manager.remove_model(model_name)
    
    input("Devam etmek için Enter...")

def menu_custom_model_settings(manager):
    """Model ayarları"""
    clear_screen()
    print_header()
    manager.list_models()
    
    model_name = input(f"\n{Fore.GREEN}Ayarlanacak model: {Style.RESET_ALL}").strip()
    
    if model_name not in manager.model_configs:
        print(f"{Fore.RED}Model bulunamadı{Style.RESET_ALL}")
        input("Devam etmek için Enter...")
        return
    
    current = manager.model_configs[model_name]
    print(f"Mevcut Confidence: {current['confidence']}")
    
    conf = input("Yeni Confidence (boş = değişme yok): ").strip()
    iou = input("Yeni IOU (boş = değişme yok): ").strip()
    
    try:
        conf = float(conf) if conf else None
        iou = float(iou) if iou else None
        manager.update_settings(model_name, conf, iou)
    except:
        print(f"{Fore.RED}Geçersiz değer{Style.RESET_ALL}")
    
    input("Devam etmek için Enter...")

def menu_toggle_custom_model(manager):
    """Modeli etkin/devre dışı"""
    clear_screen()
    print_header()
    manager.list_models()
    
    model_name = input(f"\n{Fore.GREEN}Değiştirilecek model: {Style.RESET_ALL}").strip()
    
    if model_name:
        manager.toggle_model(model_name)
    
    input("Devam etmek için Enter...")

def menu_start_custom_inference(manager, camera_manager, db, mqtt_manager):
    """Custom inference başlat"""
    clear_screen()
    print_header()

    # Kamera kaynağı seç
    enabled_sources = camera_manager.get_enabled_sources()

    if not enabled_sources:
        print(f"\n{Fore.RED}❌ Etkin kamera kaynağı yok!{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}Önce kamera kaynağı eklemelisiniz.{Style.RESET_ALL}")
        input("\nDevam etmek için Enter...")
        return

    print(f"\n{Fore.CYAN}📹 KAMERA KAYNAĞI SEÇ{Style.RESET_ALL}\n")

    source_list = list(enabled_sources.keys())
    for i, name in enumerate(source_list, 1):
        config = enabled_sources[name]
        type_icon = "🌐" if config['type'] == 'rtsp' else "📷"
        print(f"  [{i}] {type_icon} {name} ({config['type']})")

    print(f"  [0] İptal")

    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()

    try:
        choice_idx = int(choice)
        if choice_idx == 0:
            return
        if 1 <= choice_idx <= len(source_list):
            selected_name = source_list[choice_idx - 1]
            selected_config = enabled_sources[selected_name]

            source_path = selected_config['path']
            if selected_config['type'] == 'local':
                try:
                    source_path = int(source_path)
                except:
                    pass

            print(f"\n{Fore.CYAN}Inference başlatılıyor: {selected_name}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}'Q' tuşu ile çıkış{Style.RESET_ALL}\n")
            time.sleep(1)

            inference = ParallelYOLOInference(manager, db=db, mqtt_manager=mqtt_manager)
            inference.start(source=source_path)
        else:
            print(f"{Fore.RED}Geçersiz seçim{Style.RESET_ALL}")
            time.sleep(1)
    except:
        print(f"{Fore.RED}Geçersiz seçim{Style.RESET_ALL}")
        time.sleep(1)

def menu_ai_chat(config, groq_manager, gemini_chat):
    """AI sohbet menüsü - Groq veya Gemini seç"""
    clear_screen()
    print_header()
    
    default_ai = config.get('ai_chat', {}).get('default_model', 'groq')
    groq_model_name = config.get('ai_chat', {}).get('groq_model_name', 'Groq AI')
    gemini_model_name = config.get('ai_chat', {}).get('gemini_model_name', 'Gemini AI')
    
    print(f"\n{Fore.CYAN}🤖 AI SOHBET{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}Çıkmak için 'quit' yazın veya 'q' yazın {Style.RESET_ALL}\n")
    
    print(f"{Fore.YELLOW}Mevcut Default: {default_ai.upper()}{Style.RESET_ALL}\n")
    
    print("[1] 🐿️  Groq ile Sohbet")
    print("[2] ✨ Gemini ile Sohbet")
    print("[3] 🔄 Default Model ile Sohbet")
    print("[0] Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice == '1':
        if not groq_manager.client:
            print(f"\n{Fore.RED}❌ Groq API Key ayarlanmamış!{Style.RESET_ALL}")
            input("Devam etmek için Enter...")
            return
        start_chat_session(groq_manager, f"🐿️  {groq_model_name}")
    
    elif choice == '2':
        if not gemini_chat.available:
            print(f"\n{Fore.RED}❌ Gemini API Key ayarlanmamış!{Style.RESET_ALL}")
            input("Devam etmek için Enter...")
            return
        start_chat_session(gemini_chat, f"✨ {gemini_model_name}")
    
    
    elif choice == '3':
        if default_ai == 'groq':
            if not groq_manager.client:
                print(f"\n{Fore.RED}❌ Groq API Key ayarlanmamış!{Style.RESET_ALL}")
                input("Devam etmek için Enter...")
                return
            start_chat_session(groq_manager, f"🐿️  {groq_model_name}")
        else:
            if not gemini_chat.available:
                print(f"\n{Fore.RED}❌ Gemini API Key ayarlanmamış!{Style.RESET_ALL}")
                input("Devam etmek için Enter...")
                return
            start_chat_session(gemini_chat, f"✨ {gemini_model_name}")


def start_chat_session(ai_manager, model_name):
    """AI sohbet oturumu başlat"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}{model_name}{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}Çıkmak için 'quit' yazın veya 'q' yazın {Style.RESET_ALL}\n")
    
    while True:
        user_input = input(f"\n{Fore.GREEN}Sen: {Style.RESET_ALL}").strip()
        
        if user_input.lower() == 'quit' or user_input.lower() == 'q':
            break
        
        if not user_input:
            continue
        
        print(f"\n{Fore.CYAN}Düşünüyor...{Style.RESET_ALL}")
        response = ai_manager.chat(user_input)
        print(f"\n{Fore.MAGENTA}{model_name}: {Style.RESET_ALL}{response}")

def menu_sensor_data(db):
    """Sensör verileri göster"""
    clear_screen()
    print_header()
    df = db.get_sensor_data_range(24)
    print(f"\n{Fore.CYAN}Son 24 saat ({len(df)} kayıt):{Style.RESET_ALL}\n")
    print(df.tail(20).to_string())
    
    visualizer = DataVisualizer(db)
    visualizer.generate_statistics_report(24)
    input("\nDevam etmek için Enter...")

def menu_create_charts(db):
    """Grafik oluştur"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}📈 Grafik Oluşturuluyor...{Style.RESET_ALL}\n")
    visualizer = DataVisualizer(db)
    visualizer.plot_temperature_humidity(24)
    visualizer.plot_pressure_lux(24)
    input("Devam etmek için Enter...")

def menu_export_data(db):
    """Veri dışa aktar"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}💾 Veri Dışa Aktarılıyor...{Style.RESET_ALL}\n")
    db.export_to_json(f"data/export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", 24)
    db.export_to_csv(hours=24)
    input("Devam etmek için Enter...")

def menu_ai_settings(config):
    """🤖 AI SOHBET AYARLARI - Merkez Kontrol Paneli"""
    while True:
        clear_screen()
        print_header()
        print(f"\n{Fore.CYAN}🤖 AI SOHBET AYARLARI{Style.RESET_ALL}\n")
        
        # Mevcut ayarları göster
        default_ai = config.get('ai_chat', {}).get('default_model', 'groq')
        default_groq_model = config.get('ai_chat', {}).get('groq_model', 'llama-3.1-8b-instant')
        default_gemini_model = config.get('ai_chat', {}).get('gemini_model', 'gemini-2.0-flash')
        
        groq_key = config.get('groq', {}).get('api_key', '')
        gemini_key = config.get('gemini', {}).get('api_key', '')
        
        print(f"{Fore.YELLOW}📋 MEVCUT AYARLAR:{Style.RESET_ALL}\n")
        
        # Default AI Modeli
        print(f"  Default AI: {Fore.GREEN if default_ai == 'groq' else Fore.YELLOW}{default_ai.upper()}{Style.RESET_ALL}")
        
        # Groq Durumu
        groq_status = f"{Fore.GREEN}✅{Style.RESET_ALL}" if groq_key else f"{Fore.RED}❌{Style.RESET_ALL}"
        print(f"  Groq {groq_status}")
        
        if groq_key:
            masked = groq_key[:4] + '*' * (len(groq_key) - 8) + groq_key[-4:]
            print(f"    → Model: {default_groq_model}")
            print(f"    → Key: {masked}")
        else:
            print(f"    → API Key yok")
        
        # Gemini Durumu
        gemini_status = f"{Fore.GREEN}✅{Style.RESET_ALL}" if gemini_key else f"{Fore.RED}❌{Style.RESET_ALL}"
        print(f"  Gemini {gemini_status}")
        if gemini_key:
            masked = gemini_key[:4] + '*' * (len(gemini_key) - 8) + gemini_key[-4:]
            print(f"    → Model: {default_gemini_model}")
            print(f"    → Key: {masked}")
        else:
            print(f"    → API Key yok")
        
        print(f"\n{Fore.YELLOW}════════════════════════════════════════{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}[1]{Style.RESET_ALL} 🔄 Default AI Model Seç")
        print(f"  {Fore.GREEN}[2]{Style.RESET_ALL} 🐿️  Groq Ayarları")
        print(f"  {Fore.GREEN}[3]{Style.RESET_ALL} ✨ Gemini Ayarları")
        print(f"  {Fore.GREEN}[0]{Style.RESET_ALL} 🔙 Geri Dön")
        print(f"{Fore.YELLOW}════════════════════════════════════════{Style.RESET_ALL}\n")
        
        choice = input(f"{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
        
        if choice == '1':
            menu_select_default_ai(config)
        elif choice == '2':
            menu_groq_settings(config)
        elif choice == '3':
            menu_gemini_settings(config)
        elif choice == '0':
            break

def menu_select_default_ai(config):
    """Default AI Modeli Seç"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}🔄 DEFAULT AI MODEL SEÇ{Style.RESET_ALL}\n")
    
    print("[1] 🐿️  Groq (Llama)")
    print("[2] ✨ Gemini")
    print("[0] Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice == '1':
        if not config.get('ai_chat'):
            config['ai_chat'] = {}
        config['ai_chat']['default_model'] = 'groq'
        print(f"\n{Fore.GREEN}✅ Default: Groq seçildi{Style.RESET_ALL}")
        save_config(config)
    elif choice == '2':
        if not config.get('ai_chat'):
            config['ai_chat'] = {}
        config['ai_chat']['default_model'] = 'gemini'
        print(f"\n{Fore.GREEN}✅ Default: Gemini seçildi{Style.RESET_ALL}")
        save_config(config)
    
    input("Devam etmek için Enter...")

def menu_groq_settings(config):
    """Groq Ayarları"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}🐿️  GROQ AYARLARI{Style.RESET_ALL}\n")
    
    groq_config = config.get('ai_chat', {}) or {}
    groq_model = groq_config.get('groq_model', 'llama-3.1-8b-instant')
    
    print("[1] API Key Gir/Değiştir")
    print("[2] Model Seç")
    print(f"    (Mevcut: {groq_model})")
    print("[3] Türkçe Model Adı Ekle")
    print("[0] Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice == '1':
        key = input(f"\n{Fore.GREEN}Groq API Key: {Style.RESET_ALL}").strip()
        if key:
            config['groq']['api_key'] = key
            save_config(config)
            print(f"{Fore.GREEN}✅ Groq API Key kaydedildi{Style.RESET_ALL}")
    
    elif choice == '2':
        menu_select_groq_model(config)
    
    elif choice == '3':
        model_name = input(f"\n{Fore.GREEN}Model Adı (ör: Domates Danışmanı): {Style.RESET_ALL}").strip()
        if model_name:
            if not config.get('ai_chat'):
                config['ai_chat'] = {}
            config['ai_chat']['groq_model_name'] = model_name
            save_config(config)
            print(f"{Fore.GREEN}✅ Model adı kaydedildi: {model_name}{Style.RESET_ALL}")
    
    input("Devam etmek için Enter...")

def menu_select_groq_model(config):
    """Groq Model Seç"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}🐿️  GROQ MODEL SEÇ{Style.RESET_ALL}\n")
    
    models = {
        '1': 'llama-3.1-8b-instant',
        '2': 'llama-3.1-70b-versatile',
    }
    
    print("[1] llama-3.1-8b-instant (Hızlı)")
    print("[2] llama-3.1-70b-versatile (Güçlü)")
    print("[0] Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice in models:
        if not config.get('ai_chat'):
            config['ai_chat'] = {}
        config['ai_chat']['groq_model'] = models[choice]
        save_config(config)
        print(f"{Fore.GREEN}✅ Model seçildi: {models[choice]}{Style.RESET_ALL}")
        input("Devam etmek için Enter...")

def menu_gemini_settings(config):
    """Gemini Ayarları"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}✨ GEMINI AYARLARI{Style.RESET_ALL}\n")
    
    gemini_config = config.get('ai_chat', {}) or {}
    gemini_model = gemini_config.get('gemini_model', 'gemini-2.0-flash')
    
    print("[1] API Key Gir/Değiştir")
    print("[2] Model Seç")
    print(f"    (Mevcut: {gemini_model})")
    print("[3] Türkçe Model Adı Ekle")
    print("[0] Geri")
    
    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()
    
    if choice == '1':
        key = input(f"\n{Fore.GREEN}Gemini API Key: {Style.RESET_ALL}").strip()
        if key:
            config['gemini']['api_key'] = key
            save_config(config)
            print(f"{Fore.GREEN}✅ Gemini API Key kaydedildi{Style.RESET_ALL}")
    
    elif choice == '2':
        menu_select_gemini_model(config)
    
    elif choice == '3':
        model_name = input(f"\n{Fore.GREEN}Model Adı (ör: Tarım Analisti): {Style.RESET_ALL}").strip()
        if model_name:
            if not config.get('ai_chat'):
                config['ai_chat'] = {}
            config['ai_chat']['gemini_model_name'] = model_name
            save_config(config)
            print(f"{Fore.GREEN}✅ Model adı kaydedildi: {model_name}{Style.RESET_ALL}")
    
    input("Devam etmek için Enter...")

def menu_select_gemini_model(config):
    """Gemini Model Seç"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}✨ GEMINI MODEL SEÇ{Style.RESET_ALL}\n")

    models = {
        '1': 'gemini-2.0-flash',
        '2': 'gemini-2.5-flash-exp',
        '3': 'gemini-2.5-pro',
        '4': 'gemini-3-pro'
    }

    print("[1] gemini-2.0-flash (Hızlı)")
    print("[2] gemini-2.5-flash-exp (Deneysel)")
    print("[3] gemini-2.5-pro (Pro)")
    print("[4] gemini-3-pro (En Güçlü)")
    print("[0] Geri")

    choice = input(f"\n{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()

    if choice in models:
        if not config.get('ai_chat'):
            config['ai_chat'] = {}
        config['ai_chat']['gemini_model'] = models[choice]
        save_config(config)
        print(f"{Fore.GREEN}✅ Model seçildi: {models[choice]}{Style.RESET_ALL}")
        input("Devam etmek için Enter...")


# =============================================================================
# KAMERA YÖNETİMİ MENÜ FONKSİYONLARI
# =============================================================================

def menu_camera_management(camera_manager):
    """Kamera yönetimi ana menüsü"""
    while True:
        clear_screen()
        print_header()
        print(f"\n{Fore.CYAN}📹 KAMERA YÖNETİMİ{Style.RESET_ALL}\n")

        camera_manager.list_sources()

        print(f"\n{Fore.YELLOW}════════════════════════════════════════{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}[1]{Style.RESET_ALL} 📥 Kamera Kaynağı Ekle")
        print(f"  {Fore.GREEN}[2]{Style.RESET_ALL} 📦 Kamera Kaynaklarını Listele")
        print(f"  {Fore.GREEN}[3]{Style.RESET_ALL} ❌ Kamera Kaynağı Sil")
        print(f"  {Fore.GREEN}[4]{Style.RESET_ALL} ✅/❌ Kamera Kaynağını Etkin/Devre Dışı")
        print(f"  {Fore.GREEN}[5]{Style.RESET_ALL} 🔍 Kamera Kaynağını Test Et")
        print(f"  {Fore.GREEN}[0]{Style.RESET_ALL} 🔙 Geri Dön")
        print(f"{Fore.YELLOW}════════════════════════════════════════{Style.RESET_ALL}\n")

        choice = input(f"{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()

        if choice == '1':
            menu_add_camera_source(camera_manager)
        elif choice == '2':
            menu_list_camera_sources(camera_manager)
        elif choice == '3':
            menu_remove_camera_source(camera_manager)
        elif choice == '4':
            menu_toggle_camera_source(camera_manager)
        elif choice == '5':
            menu_test_camera_source(camera_manager)
        elif choice == '0':
            break


def menu_add_camera_source(camera_manager):
    """Kamera kaynağı ekleme wizard'ı"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}📥 KAMERA KAYNAĞI EKLE{Style.RESET_ALL}\n")

    print("[1] 📷 Lokal Kamera (USB/Webcam)")
    print("[2] 🌐 RTSP Kamera")
    print("[3] 🔧 Lokal Kamera Tarama (Otomatik Bulma)")
    print("[0] İptal")

    source_type_choice = input(f"\n{Fore.GREEN}Kaynak Tipi: {Style.RESET_ALL}").strip()

    if source_type_choice == '0':
        return
    
    # Otomatik tarama
    if source_type_choice == '3':
        print(f"\n{Fore.CYAN}→ Lokal kameralar taranıyor...{Style.RESET_ALL}")
        found_cameras = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found_cameras.append(i)
                print(f"{Fore.GREEN}✓ Kamera {i} bulundu{Style.RESET_ALL}")
                cap.release()
        
        if not found_cameras:
            print(f"{Fore.YELLOW}⚠ Kamera bulunamadı{Style.RESET_ALL}")
            print(f"   Sorun giderme:")
            print(f"   - Linux: ls -la /dev/video*")
            print(f"   - İzin: sudo usermod -a -G video $USER")
            input("\nDevam etmek için Enter...")
            return
        
        name = input(f"{Fore.GREEN}Kamera Adı: {Style.RESET_ALL}").strip()
        if not name:
            print(f"{Fore.RED}❌ Ad boş olamaz{Style.RESET_ALL}")
            input("Devam etmek için Enter...")
            return
        
        camera_id = str(found_cameras[0])
        camera_manager.add_source(name, 'local', camera_id, 30)
        input("\nDevam etmek için Enter...")
        return

    name = input(f"{Fore.GREEN}Kamera Adı (örn: 'Ana Kamera'): {Style.RESET_ALL}").strip()

    if not name:
        print(f"{Fore.RED}❌ Ad boş olamaz{Style.RESET_ALL}")
        input("Devam etmek için Enter...")
        return

    if source_type_choice == '1':
        # Lokal kamera
        print(f"\n{Fore.CYAN}ℹ Kamera ID'sini girin (genellikle 0){Style.RESET_ALL}")
        camera_id = input(f"{Fore.GREEN}Kamera ID (0, 1, 2...): {Style.RESET_ALL}").strip()
        if not camera_id:
            camera_id = '0'

        fps = input(f"{Fore.GREEN}FPS (varsayılan 30): {Style.RESET_ALL}").strip()
        if not fps:
            fps = 30
        else:
            try:
                fps = int(fps)
            except:
                fps = 30

        camera_manager.add_source(name, 'local', camera_id, fps)
        print(f"\n{Fore.YELLOW}💡 İpucu: Sağ üst menüden 'Kamera Test Et' seçeneğini kullanabilirsiniz{Style.RESET_ALL}")

    elif source_type_choice == '2':
        # RTSP kamera
        rtsp_url = input(f"{Fore.GREEN}RTSP URL (örn: rtsp://192.168.1.100:554/stream): {Style.RESET_ALL}").strip()

        if not rtsp_url:
            print(f"{Fore.RED}❌ RTSP URL boş olamaz{Style.RESET_ALL}")
            input("Devam etmek için Enter...")
            return

        fps = input(f"{Fore.GREEN}FPS (varsayılan 30): {Style.RESET_ALL}").strip()
        if not fps:
            fps = 30
        else:
            try:
                fps = int(fps)
            except:
                fps = 30

        camera_manager.add_source(name, 'rtsp', rtsp_url, fps)
        print(f"\n{Fore.YELLOW}💡 İpucu: RTSP akışı uygun ise 'Kamera Test Et' ile kontrol edin{Style.RESET_ALL}")
    else:
        print(f"{Fore.RED}❌ Geçersiz seçim{Style.RESET_ALL}")

    input("\nDevam etmek için Enter...")


def menu_list_camera_sources(camera_manager):
    """Kamera kaynaklarını listele"""
    clear_screen()
    print_header()
    camera_manager.list_sources()
    input("\nDevam etmek için Enter...")


def menu_remove_camera_source(camera_manager):
    """Kamera kaynağı silme"""
    clear_screen()
    print_header()
    camera_manager.list_sources()

    camera_name = input(f"\n{Fore.GREEN}Silinecek kamera adı: {Style.RESET_ALL}").strip()

    if camera_name:
        camera_manager.remove_source(camera_name)

    input("Devam etmek için Enter...")


def menu_toggle_camera_source(camera_manager):
    """Kamera kaynağını etkin/devre dışı"""
    clear_screen()
    print_header()
    camera_manager.list_sources()

    camera_name = input(f"\n{Fore.GREEN}Değiştirilecek kamera: {Style.RESET_ALL}").strip()

    if camera_name:
        camera_manager.toggle_source(camera_name)

    input("Devam etmek için Enter...")


def menu_test_camera_source(camera_manager):
    """Kamera kaynağını test et"""
    clear_screen()
    print_header()
    camera_manager.list_sources()

    camera_name = input(f"\n{Fore.GREEN}Test edilecek kamera: {Style.RESET_ALL}").strip()

    if camera_name:
        camera_manager.test_source(camera_name)

    input("Devam etmek için Enter...")


# =============================================================================
# MQTT AYARLARI MENÜSÜ
# =============================================================================

def menu_mqtt_settings(config, mqtt_manager):
    """MQTT ayarları menüsü"""
    clear_screen()
    print_header()
    print(f"\n{Fore.CYAN}📡 MQTT AYARLARI{Style.RESET_ALL}\n")

    mqtt_config = config.get('mqtt', {})
    current_broker = mqtt_config.get('broker', DEFAULT_MQTT_BROKER)
    current_port = mqtt_config.get('port', 1883)
    current_topic = mqtt_config.get('topic', 'sensor/data')

    print(f"{Fore.YELLOW}Mevcut Ayarlar:{Style.RESET_ALL}")
    print(f"  Broker: {current_broker}")
    print(f"  Port: {current_port}")
    print(f"  Topic: {current_topic}")
    print(f"  Durum: {'✅ Bağlı' if mqtt_manager.connected else '❌ Bağlı değil'}")

    print(f"\n{Fore.YELLOW}════════════════════════════════════════{Style.RESET_ALL}")
    print("[1] Broker Adresi Değiştir")
    print("[2] Port Değiştir")
    print("[3] Topic Değiştir")
    print("[4] MQTT'yi Yeniden Başlat")
    print("[0] Geri")
    print(f"{Fore.YELLOW}════════════════════════════════════════{Style.RESET_ALL}\n")

    choice = input(f"{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()

    if choice == '1':
        broker = input(f"\n{Fore.GREEN}Yeni Broker Adresi (örn: localhost, 192.168.1.100): {Style.RESET_ALL}").strip()
        if broker:
            if not config.get('mqtt'):
                config['mqtt'] = {}
            config['mqtt']['broker'] = broker
            save_config(config)
            print(f"{Fore.GREEN}✅ Broker kaydedildi: {broker}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}⚠ Değişikliklerin geçerli olması için MQTT'yi yeniden başlatın{Style.RESET_ALL}")

    elif choice == '2':
        port = input(f"\n{Fore.GREEN}Yeni Port (varsayılan 1883): {Style.RESET_ALL}").strip()
        if port:
            try:
                port = int(port)
                if not config.get('mqtt'):
                    config['mqtt'] = {}
                config['mqtt']['port'] = port
                save_config(config)
                print(f"{Fore.GREEN}✅ Port kaydedildi: {port}{Style.RESET_ALL}")
                print(f"{Fore.YELLOW}⚠ Değişikliklerin geçerli olması için MQTT'yi yeniden başlatın{Style.RESET_ALL}")
            except:
                print(f"{Fore.RED}❌ Geçersiz port{Style.RESET_ALL}")

    elif choice == '3':
        topic = input(f"\n{Fore.GREEN}Yeni Topic (örn: sensor/data): {Style.RESET_ALL}").strip()
        if topic:
            if not config.get('mqtt'):
                config['mqtt'] = {}
            config['mqtt']['topic'] = topic
            save_config(config)
            print(f"{Fore.GREEN}✅ Topic kaydedildi: {topic}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}⚠ Değişikliklerin geçerli olması için MQTT'yi yeniden başlatın{Style.RESET_ALL}")

    elif choice == '4':
        print(f"\n{Fore.CYAN}MQTT yeniden başlatılıyor...{Style.RESET_ALL}")
        mqtt_manager.stop()
        time.sleep(1)

        mqtt_cfg = config.get('mqtt', {})
        success = mqtt_manager.start(
            broker=mqtt_cfg.get('broker', DEFAULT_MQTT_BROKER),
            port=mqtt_cfg.get('port', 1883),
            topic=mqtt_cfg.get('topic', 'sensor/data')
        )

        if success:
            print(f"{Fore.GREEN}✅ MQTT yeniden başlatıldı{Style.RESET_ALL}")
        else:
            print(f"{Fore.RED}❌ MQTT başlatılamadı{Style.RESET_ALL}")

    input("\nDevam etmek için Enter...")


def load_config():
    """Ayarları yükle"""
    config_file = "config/system_config.json"
    
    default_config = {
        "groq": {"api_key": ""},
        "gemini": {"api_key": ""},
        "mqtt": {"broker": DEFAULT_MQTT_BROKER, "port": 1883, "topic": "sensor/data"},
        "ai_chat": {
            "default_model": "groq",
            "groq_model": "llama-3.1-8b-instant",
            "groq_model_name": "Groq AI (Tarım Danışmanı)",
            "gemini_model": "gemini-2.5-flash",
            "gemini_model_name": "Gemini AI (Tarım Analisti)"
        }
    }
    
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
    else:
        save_config(default_config)
        config = default_config

    env_broker = os.environ.get("MQTT_BROKER", "").strip()
    if env_broker:
        config.setdefault("mqtt", {})
        config["mqtt"]["broker"] = env_broker

    return config

def save_config(config):
    """Ayarları kaydet"""
    with open("config/system_config.json", 'w') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"{Fore.GREEN}✓ Ayarlar kaydedildi{Style.RESET_ALL}")

def main():
    """Ana menü"""
    config = load_config()

    # Sistemleri başlat
    db = SensorDatabase()
    mqtt_manager = MQTTManager(db)
    groq_manager = GroqAIManager(api_key=config.get('groq', {}).get('api_key', ''), db=db)
    # gemini_analyzer = GeminiVisionAnalyzer(api_key=config.get('gemini', {}).get('api_key', ''), db=db)
    gemini_chat = GeminiChatManager(
        api_key=config.get('gemini', {}).get('api_key', ''),
        db=db,
        model_name=config.get('ai_chat', {}).get('gemini_model', 'gemini-2.5-flash')
    )
    custom_model_manager = CustomModelManager()
    camera_manager = CameraSourceManager()

    mqtt_cfg = config.get('mqtt', {})
    mqtt_manager.start(
        broker=mqtt_cfg.get('broker', DEFAULT_MQTT_BROKER),
        port=mqtt_cfg.get('port', 1883),
        topic=mqtt_cfg.get('topic', 'sensor/data')
    )

    print(f"{Fore.GREEN}✓ Sistem hazır!{Style.RESET_ALL}\n")
    time.sleep(1)

    while True:
        clear_screen()
        print_header()
        print_sensor_status(mqtt_manager)

        custom_count = len(custom_model_manager.get_enabled_models())
        total_custom = len(custom_model_manager.model_configs)

        camera_count = len(camera_manager.get_enabled_sources())
        total_cameras = len(camera_manager.sources)

        print(f"\n{Fore.YELLOW}📦 Etkin Custom Model: {custom_count}/{total_custom}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}📹 Etkin Kamera: {camera_count}/{total_cameras}{Style.RESET_ALL}\n")

        print(f"{Fore.YELLOW}═══════════════════════════════════════════════{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  🎥 KAMERA & MODEL YÖNETİMİ{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}───────────────────────────────────────────────{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}[1]{Style.RESET_ALL} 📹 Kamera Yönetimi")
        print(f"  {Fore.GREEN}[2]{Style.RESET_ALL} 📥 Custom Model Ekle")
        print(f"  {Fore.GREEN}[3]{Style.RESET_ALL} 📦 Custom Modelleri Listele")
        print(f"  {Fore.GREEN}[4]{Style.RESET_ALL} ❌ Custom Model Sil")
        print(f"  {Fore.GREEN}[5]{Style.RESET_ALL} ⚙️  Custom Model Ayarları")
        print(f"  {Fore.GREEN}[6]{Style.RESET_ALL} ✅/❌ Custom Modeli Etkin/Devre Dışı")
        print(f"  {Fore.GREEN}[14]{Style.RESET_ALL} 🔧 Kamera Sorun Giderme")
        print(f"{Fore.YELLOW}───────────────────────────────────────────────{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  🚀 İŞLEMLER{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}───────────────────────────────────────────────{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}[7]{Style.RESET_ALL} 🚀 YOLO Inference Başlat (Kamera + MQTT)")
        print(f"  {Fore.GREEN}[8]{Style.RESET_ALL} 🤖 AI Sohbet")
        print(f"  {Fore.GREEN}[9]{Style.RESET_ALL} 📊 Sensör Verisi Göster")
        print(f"  {Fore.GREEN}[10]{Style.RESET_ALL} 📈 Grafik Oluştur")
        print(f"  {Fore.GREEN}[11]{Style.RESET_ALL} 💾 Veri Dışa Aktar")
        print(f"{Fore.YELLOW}───────────────────────────────────────────────{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  ⚙️  AYARLAR{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}───────────────────────────────────────────────{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}[12]{Style.RESET_ALL} ⚙️  AI Sohbet Ayarları")
        print(f"  {Fore.GREEN}[13]{Style.RESET_ALL} ⚙️  MQTT Ayarları")
        print(f"  {Fore.GREEN}[14]{Style.RESET_ALL} ⚙️  Kamera Sorun Giderme")

        print(f"  {Fore.GREEN}[0]{Style.RESET_ALL} 🚪 Çıkış")
        print(f"{Fore.YELLOW}═══════════════════════════════════════════════{Style.RESET_ALL}\n")

        choice = input(f"{Fore.GREEN}Seçim: {Style.RESET_ALL}").strip()

        if choice == '1':
            menu_camera_management(camera_manager)
        elif choice == '2':
            menu_add_custom_model(custom_model_manager)
        elif choice == '3':
            menu_list_custom_models(custom_model_manager)
        elif choice == '4':
            menu_remove_custom_model(custom_model_manager)
        elif choice == '5':
            menu_custom_model_settings(custom_model_manager)
        elif choice == '6':
            menu_toggle_custom_model(custom_model_manager)
        elif choice == '7':
            menu_start_custom_inference(custom_model_manager, camera_manager, db, mqtt_manager)
        elif choice == '8':
            menu_ai_chat(config, groq_manager, gemini_chat)
        elif choice == '9':
            menu_sensor_data(db)
        elif choice == '10':
            menu_create_charts(db)
        elif choice == '11':
            menu_export_data(db)
        elif choice == '12':
            menu_ai_settings(config)
        elif choice == '13':
            menu_mqtt_settings(config, mqtt_manager)
        elif choice == '14':
            diagnose_camera_issues()
            input(f"{Fore.YELLOW}Devam etmek için Enter...{Style.RESET_ALL}")
        elif choice == '0':
            print(f"\n{Fore.YELLOW}Çıkılıyor...{Style.RESET_ALL}")
            mqtt_manager.stop()
            break
        else:
            print(f"{Fore.RED}Geçersiz seçim!{Style.RESET_ALL}")
            time.sleep(1)
    
    print(f"\n{Fore.GREEN}Güle güle! 🌾{Style.RESET_ALL}\n")


if __name__ == '__main__':
    if not YOLO_AVAILABLE:
        print(f"{Fore.RED}YOLO yüklü değil! pip install ultralytics{Style.RESET_ALL}")
        exit(1)
    
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Ctrl+C ile çıkıldı{Style.RESET_ALL}")
        print(f"\n{Fore.YELLOW}Çıkıldı{Style.RESET_ALL}")
