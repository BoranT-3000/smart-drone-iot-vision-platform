import cv2
import time

RTSP_URL = "rtsp://pi:pipi@10.164.85.175:8554/cam"

# Gecikmeyi düşürmek için FFMPEG backend
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

# Buffer'ı küçült (latency düşer)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("RTSP stream açılamadı")

prev_time = time.time()
fps_counter = 0
fps = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame alınamadı")
        break

    fps_counter += 1
    now = time.time()

    if now - prev_time >= 1.0:
        fps = fps_counter
        fps_counter = 0
        prev_time = now

    cv2.putText(
        frame,
        f"FPS: {fps}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imshow("RTSP Stream", frame)

    if cv2.waitKey(1) & 0xFF == 27 & 0xFF == ord('q'):  # ESC & 'q' ile çıkış
        print("Çıkılıyor...")
        break

cap.release()
cv2.destroyAllWindows()
print("Bitti!")
