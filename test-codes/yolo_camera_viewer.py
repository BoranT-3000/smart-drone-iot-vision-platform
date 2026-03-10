import cv2
import time
from ultralytics import YOLO

RTSP_URL = "rtsp://pi:pipi@10.164.85.175:8554/cam"

# YOLOv8 Nano modelini yükle
print("YOLOv8 Nano modeli yükleniyor...")
model = YOLO('yolov8n.pt')  # Nano model (en hafif)

# RTSP stream'i aç
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("RTSP stream açılamadı")

print("Stream başladı!")

prev_time = time.time()
fps_counter = 0
fps = 0
detection_fps = 0
detection_time = 0

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Frame alınamadı")
        break
    
    fps_counter += 1
    now = time.time()
    
    # FPS hesapla (1 saniyede bir)
    if now - prev_time >= 1.0:
        fps = fps_counter
        fps_counter = 0
        prev_time = now
    
    # YOLOv8 ile tespit yap
    detection_start = time.time()
    results = model(frame, conf=0.5, verbose=False)  # confidence threshold 0.5
    detection_time = time.time() - detection_start
    detection_fps = 1 / detection_time if detection_time > 0 else 0
    
    # Sonuçları frame'e çiz
    annotated_frame = results[0].plot()
    
    # FPS bilgisi ekle
    cv2.putText(
        annotated_frame,
        f"Stream FPS: {fps}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    
    # Tespit FPS'i ekle
    cv2.putText(
        annotated_frame,
        f"Detection FPS: {detection_fps:.1f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    
    # Tespit sayısı
    detections = len(results[0].boxes)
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
    
    # Ekranda göster
    cv2.imshow("YOLOv8 Nano - Nesne Tespiti", annotated_frame)
    
    # ESC veya 'q' tuşu ile çıkış
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        print("Çıkılıyor...")
        break

cap.release()
cv2.destroyAllWindows()
print("Bitti!")