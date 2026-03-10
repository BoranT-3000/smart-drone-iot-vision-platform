#!/usr/bin/env python3
"""
=============================================================================
STANDALONE MULTI-THREAD CAMERA TEST
=============================================================================
Bu dosya doğrudan çalıştırılabilir - Flask gerektirmez
Test etmek için: python test_camera.py
=============================================================================
"""

import cv2
import time
import threading
import numpy as np
from collections import deque

try:
    from ultralytics import YOLO
except ImportError:
    print("❌ ultralytics yüklü değil!")
    print("   pip install ultralytics")
    exit(1)


class CameraSystem:
    """Thread-safe multi-model kamera sistemi"""
    
    def __init__(self):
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
        
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.frame_ready = threading.Event()
        self.frame_count = 0
        
        self.model_results = {}
        self.results_lock = threading.Lock()
        
        self.threads = []
        self.current_instance_id = 0
    
    def get_new_instance_id(self):
        with self._system_lock:
            self._instance_counter += 1
            return self._instance_counter


# Global
camera_system = CameraSystem()

# Config
config = {
    "video_source": 0,
    "camera_width": 640,
    "camera_height": 480,
    "inference_width": 416,
    "inference_height": 416,
    "confidence": 0.5,
    "max_det": 30,
}

# Model cache
model_cache = {}


def get_model(model_key):
    """Model'i cache'den al veya yükle"""
    if model_key in model_cache:
        return model_cache[model_key]
    
    try:
        print(f"  → Model yükleniyor: {model_key}")
        model = YOLO(model_key)
        
        # Warmup
        dummy = np.zeros((config["inference_height"], config["inference_width"], 3), dtype=np.uint8)
        model.predict(dummy, verbose=False)
        
        model_cache[model_key] = model
        print(f"  ✓ Model hazır: {model_key}")
        return model
    except Exception as e:
        print(f"  ✗ Model hatası ({model_key}): {e}")
        return None


def capture_worker(instance_id):
    """Frame yakalama thread'i"""
    print(f"[CAPTURE-{instance_id}] Başladı")
    
    cap = cv2.VideoCapture(config["video_source"])
    
    if isinstance(config["video_source"], int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera_width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera_height"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 60)
    
    if not cap.isOpened():
        print(f"[CAPTURE-{instance_id}] ❌ Kamera açılamadı!")
        camera_system.stop_requested = True
        return
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAPTURE-{instance_id}] Kamera: {w}x{h}")
    
    frame_count = 0
    fps_time = time.time()
    fps = 0
    
    while not camera_system.stop_requested:
        ret, frame = cap.read()
        if not ret:
            continue
        
        if frame.shape[1] != config["camera_width"] or frame.shape[0] != config["camera_height"]:
            frame = cv2.resize(frame, (config["camera_width"], config["camera_height"]))
        
        with camera_system.frame_lock:
            camera_system.current_frame = frame
            camera_system.frame_count += 1
        camera_system.frame_ready.set()
        
        frame_count += 1
        now = time.time()
        if now - fps_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_time = now
            camera_system.fps = fps
    
    cap.release()
    print(f"[CAPTURE-{instance_id}] Durdu - FPS: {fps}")


def inference_worker(model_key, color, instance_id):
    """Model inference thread'i (her model için ayrı)"""
    print(f"[MODEL-{model_key}-{instance_id}] Başladı")
    
    model = get_model(model_key)
    if model is None:
        return
    
    inference_count = 0
    fps_time = time.time()
    model_fps = 0
    last_frame_id = -1
    
    scale_x = config["camera_width"] / config["inference_width"]
    scale_y = config["camera_height"] / config["inference_height"]
    
    while not camera_system.stop_requested:
        if not camera_system.frame_ready.wait(timeout=0.1):
            continue
        
        with camera_system.frame_lock:
            if camera_system.current_frame is None:
                continue
            current_id = camera_system.frame_count
            if current_id == last_frame_id:
                continue
            frame = camera_system.current_frame.copy()
            last_frame_id = current_id
        
        # Inference
        inference_frame = cv2.resize(frame, (config["inference_width"], config["inference_height"]))
        
        try:
            results = model.predict(inference_frame, conf=config["confidence"], 
                                    verbose=False, max_det=config["max_det"])
            
            boxes = []
            classes = []
            
            for r in results:
                if r.boxes is not None:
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
                            'color': color,
                        })
                        classes.append(name)
            
            with camera_system.results_lock:
                camera_system.model_results[model_key] = {
                    'boxes': boxes,
                    'classes': list(set(classes)),
                    'fps': model_fps
                }
            
            inference_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                model_fps = inference_count
                inference_count = 0
                fps_time = now
                
        except Exception as e:
            print(f"[MODEL-{model_key}] Hata: {e}")
    
    print(f"[MODEL-{model_key}-{instance_id}] Durdu - FPS: {model_fps}")


def display_worker(instance_id):
    """Display thread'i"""
    window_name = f"DRONE Vision [{instance_id}]"
    print(f"[DISPLAY-{instance_id}] Pencere: {window_name}")
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, config["camera_width"], config["camera_height"])
    
    frame_count = 0
    fps_time = time.time()
    display_fps = 0
    
    # İlk frame bekle
    start = time.time()
    while camera_system.current_frame is None and not camera_system.stop_requested:
        if time.time() - start > 10:
            print(f"[DISPLAY-{instance_id}] Timeout!")
            camera_system.stop_requested = True
            break
        
        blank = np.zeros((config["camera_height"], config["camera_width"], 3), dtype=np.uint8)
        cv2.putText(blank, "Baslatiliyor...", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.imshow(window_name, blank)
        if cv2.waitKey(100) & 0xFF in [ord('q'), 27]:
            camera_system.stop_requested = True
            break
    
    while not camera_system.stop_requested:
        with camera_system.frame_lock:
            if camera_system.current_frame is None:
                continue
            frame = camera_system.current_frame.copy()
        
        with camera_system.results_lock:
            all_results = dict(camera_system.model_results)
        
        total_det = 0
        det_fps_sum = 0
        
        # Kutuları çiz
        for model_key, result in all_results.items():
            det_fps_sum += result.get('fps', 0)
            for box in result.get('boxes', []):
                x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
                color = box['color']
                label = box['label']
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1-th-10), (x1+tw+5, y1), color, -1)
                cv2.putText(frame, label, (x1+2, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                total_det += 1
        
        # FPS
        frame_count += 1
        now = time.time()
        if now - fps_time >= 1.0:
            display_fps = frame_count
            frame_count = 0
            fps_time = now
            camera_system.detection_fps = det_fps_sum // max(len(all_results), 1)
            camera_system.detection_count = total_det
        
        # Overlay
        fps_color = (0, 255, 0) if display_fps >= 30 else (0, 165, 255) if display_fps >= 20 else (0, 0, 255)
        cv2.putText(frame, f"Display: {display_fps} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        cv2.putText(frame, f"Camera: {camera_system.fps} FPS", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        
        y = 80
        for model_key, result in all_results.items():
            cv2.putText(frame, f"{model_key}: {result.get('fps', 0)} FPS", (10, y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            y += 22
        
        cv2.putText(frame, f"Total: {total_det} objects", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        cv2.putText(frame, "'Q' or 'ESC' to exit", (10, config["camera_height"]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)
        
        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print(f"[DISPLAY-{instance_id}] Kapatma isteği")
            camera_system.stop_requested = True
            break
    
    try:
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
    except:
        pass
    
    print(f"[DISPLAY-{instance_id}] Pencere kapatıldı")


def start_system(model_keys):
    """Sistemi başlat"""
    if camera_system.is_running:
        print("⚠ Zaten çalışıyor, durduruluyor...")
        stop_system()
        time.sleep(0.5)
    
    camera_system.reset()
    instance_id = camera_system.get_new_instance_id()
    
    if not model_keys:
        print("❌ Model listesi boş!")
        return False
    
    camera_system.is_running = True
    camera_system.active_models = list(model_keys)
    
    print("\n" + "=" * 60)
    print(f"🚀 MULTI-THREAD CAMERA (Instance #{instance_id})")
    print("=" * 60)
    print(f"📹 Kaynak: {config['video_source']}")
    print(f"🧠 Modeller: {', '.join(model_keys)}")
    print("⌨️  'Q' veya 'ESC' ile çıkış")
    print("=" * 60 + "\n")
    
    colors = [(0,255,0), (255,0,0), (0,0,255), (255,255,0), (255,0,255), (0,255,255)]
    
    # Capture thread
    t = threading.Thread(target=capture_worker, args=(instance_id,), daemon=True)
    t.start()
    camera_system.threads.append(t)
    time.sleep(0.3)
    
    # Model thread'leri
    for i, model_key in enumerate(model_keys):
        t = threading.Thread(target=inference_worker, args=(model_key, colors[i % len(colors)], instance_id), daemon=True)
        t.start()
        camera_system.threads.append(t)
    
    time.sleep(0.5)
    
    # Display (blocking)
    display_worker(instance_id)
    
    # Cleanup
    camera_system.stop_requested = True
    for t in camera_system.threads:
        t.join(timeout=2)
    
    camera_system.is_running = False
    camera_system.threads = []
    
    print("\n✓ Sistem durdu\n")
    return True


def stop_system():
    """Sistemi durdur"""
    if not camera_system.is_running:
        return
    
    camera_system.stop_requested = True
    camera_system.frame_ready.set()
    
    for t in camera_system.threads:
        t.join(timeout=2)
    
    camera_system.is_running = False
    try:
        cv2.destroyAllWindows()
    except:
        pass


# ============ MAIN ============
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Multi-Thread Camera Test')
    parser.add_argument('-s', '--source', default=0, help='Video kaynağı (0, 1, veya RTSP URL)')
    parser.add_argument('-m', '--models', nargs='+', default=['yolov8n.pt'], 
                        help='YOLO model dosyaları (örn: yolov8n.pt yolov8s.pt)')
    parser.add_argument('-w', '--width', type=int, default=640, help='Kamera genişliği')
    parser.add_argument('-h2', '--height', type=int, default=480, help='Kamera yüksekliği')
    parser.add_argument('-c', '--conf', type=float, default=0.5, help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Config güncelle
    try:
        config['video_source'] = int(args.source)
    except:
        config['video_source'] = args.source
    
    config['camera_width'] = args.width
    config['camera_height'] = args.height
    config['confidence'] = args.conf
    
    print("\n" + "=" * 60)
    print("MULTI-THREAD CAMERA SYSTEM TEST")
    print("=" * 60)
    print(f"Kaynak: {config['video_source']}")
    print(f"Modeller: {args.models}")
    print(f"Çözünürlük: {config['camera_width']}x{config['camera_height']}")
    print(f"Confidence: {config['confidence']}")
    print("=" * 60)
    
    try:
        # İlk çalıştırma
        print("\n[TEST 1] Başlatılıyor...")
        start_system(args.models)
        
        # İkinci çalıştırma testi
        print("\n" + "-" * 40)
        print("İkinci kez başlatmak için Enter'a basın...")
        print("(Tekrar açılma testİ)")
        print("-" * 40)
        input()
        
        print("\n[TEST 2] Tekrar başlatılıyor...")
        start_system(args.models)
        
        # Çoklu model testi
        if len(args.models) == 1:
            print("\n" + "-" * 40)
            print("Çoklu model testi için Enter'a basın...")
            print("-" * 40)
            input()
            
            print("\n[TEST 3] Çoklu model ile başlatılıyor...")
            start_system(['yolov8n.pt', 'yolov8s.pt'])
        
    except KeyboardInterrupt:
        print("\n\n⚠ Keyboard interrupt!")
        stop_system()
    
    print("\n✓ Test tamamlandı")