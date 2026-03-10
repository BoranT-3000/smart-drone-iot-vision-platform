import cv2
import time
import threading
from ultralytics import YOLO
from queue import Queue
from collections import deque

RTSP_URL = "rtsp://pi:pipi@10.164.85.175:8554/cam"

# YOLOv8 Nano modelini yükle
print("YOLOv8 Nano modeli yükleniyor...")
model = YOLO('yolov8n.pt')

# Queue'lar: bir thread'ten diğerine veri geçişi için
frame_queue = Queue(maxsize=2)  # En fazla 2 frame buffer
result_queue = Queue(maxsize=1)

# Stop flag
stop_event = threading.Event()

def stream_reader():
    """Thread 1: RTSP stream'den frame oku"""
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("ERROR: RTSP stream açılamadı")
        stop_event.set()
        return
    
    print("✓ Stream okuma thread'i başladı")
    
    stream_fps = 0
    fps_counter = 0
    prev_time = time.time()
    
    while not stop_event.is_set():
        ret, frame = cap.read()
        
        if not ret:
            print("ERROR: Frame alınamadı")
            stop_event.set()
            break
        
        fps_counter += 1
        now = time.time()
        
        # FPS hesapla
        if now - prev_time >= 1.0:
            stream_fps = fps_counter
            fps_counter = 0
            prev_time = now
        
        # Queue'ya ekle (eski frame varsa sil)
        try:
            frame_queue.put_nowait((frame, stream_fps))
        except:
            pass  # Queue dolu, en eski frame'i skip et
    
    cap.release()
    print("✓ Stream okuma thread'i kapandı")

def detector():
    """Thread 2: YOLOv8 ile nesne tespiti yap"""
    print("✓ Tespit thread'i başladı")
    
    detection_fps = 0
    detection_counter = 0
    prev_time = time.time()
    
    while not stop_event.is_set():
        try:
            frame, stream_fps = frame_queue.get(timeout=1)
        except:
            continue
        
        # YOLOv8 ile tespit
        detection_start = time.time()
        results = model(frame, conf=0.5, verbose=False)
        detection_time = time.time() - detection_start
        
        detection_counter += 1
        now = time.time()
        
        # Detection FPS hesapla
        if now - prev_time >= 1.0:
            detection_fps = detection_counter
            detection_counter = 0
            prev_time = now
        
        # Sonuçları frame'e çiz
        annotated_frame = results[0].plot()
        
        # Bilgileri ekle
        detections = len(results[0].boxes)
        
        cv2.putText(
            annotated_frame,
            f"Stream FPS: {stream_fps}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        
        cv2.putText(
            annotated_frame,
            f"Detection FPS: {detection_fps}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        
        cv2.putText(
            annotated_frame,
            f"Detections: {detections}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )
        
        cv2.putText(
            annotated_frame,
            f"Detection Time: {detection_time*1000:.1f}ms",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        
        # Result queue'ya koy
        try:
            result_queue.put_nowait(annotated_frame)
        except:
            pass
    
    print("✓ Tespit thread'i kapandı")

# Thread'leri başlat
reader_thread = threading.Thread(target=stream_reader, daemon=True)
detector_thread = threading.Thread(target=detector, daemon=True)

reader_thread.start()
detector_thread.start()

print("\n=== YOLOv8 Nano Nesne Tespiti (Threading) ===")
print("Stream ve tespit ayrı thread'lerde çalışıyor")
print("Çıkmak için 'q' tuşuna basın\n")

display_fps = 0
display_counter = 0
prev_time = time.time()

# Main thread: display
while True:
    try:
        frame = result_queue.get(timeout=1)
    except:
        continue
    
    display_counter += 1
    now = time.time()
    
    if now - prev_time >= 1.0:
        display_fps = display_counter
        display_counter = 0
        prev_time = now
    
    cv2.putText(
        frame,
        f"Display FPS: {display_fps}",
        (20, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    
    cv2.imshow("YOLOv8 Nano - Threading Optimized", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        print("\nÇıkılıyor...")
        stop_event.set()
        break

# Thread'lerin bitmesini bekle
reader_thread.join(timeout=2)
detector_thread.join(timeout=2)

cv2.destroyAllWindows()
print("✓ Bitti!")