import cv2
import time
import threading
from queue import Queue
from flask import Flask, render_template, jsonify, request
from ultralytics import YOLO

app = Flask(__name__, template_folder='.')

# --- AYARLAR ---
VIDEO_SOURCE = 0     # Webcam
SKIP_FRAMES = 1      # Her 2 karede 1 YOLO çalışsın (0 = her karede)
RESIZE_W = 640       # İşlemciyi yormamak için genişlik
QUEUE_SIZE = 2       # Frame queue boyutu

# Modeli bir kere yükle (Global) + Optimizasyon
print("YOLOv8 Nano Modeli Hazırlanıyor...")
model = YOLO('yolov8n.pt')
model.fuse()  # Model optimizasyonu (inference hızlandırma)

# --- GLOBAL DEĞİŞKENLER ---
app_state = {
    "is_running": False,
    "fps": 0,
    "detections": [],
    "status": "BEKLİYOR"
}
state_lock = threading.Lock()

# Queue'lar (Thread'ler arası iletişim)
frame_queue = Queue(maxsize=QUEUE_SIZE)
result_queue = Queue(maxsize=QUEUE_SIZE)
stop_event = threading.Event()


def frame_capture_thread():
    """
    THREAD 1: Kameradan sürekli frame okur ve queue'ya atar
    Bu thread sadece frame okumaya odaklanır (en hızlı şekilde)
    """
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Buffer'ı küçült (gecikme azalır)
    
    if not cap.isOpened():
        with state_lock:
            app_state["status"] = "KAMERA HATASI!"
            app_state["is_running"] = False
        stop_event.set()
        return
    
    print(">>> KAMERA THREAD BAŞLATILDI <<<")
    
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Queue dolu ise eski frame'i at, yeni frame'i koy
        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except:
                pass
        
        try:
            frame_queue.put(frame, block=False)
        except:
            pass
    
    cap.release()
    print(">>> KAMERA THREAD SONLANDI <<<")


def inference_thread():
    """
    THREAD 2: Queue'dan frame alır, YOLO çalıştırır, sonuçları başka queue'ya atar
    Bu thread sadece AI hesaplamalarına odaklanır
    """
    print(">>> INFERENCE THREAD BAŞLATILDI <<<")
    frame_count = 0
    
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=0.5)
        except:
            continue
        
        frame_count += 1
        
        # Frame skipping mantığı
        if frame_count % (SKIP_FRAMES + 1) != 0:
            # YOLO çalıştırma, sadece frame'i result queue'ya at
            if result_queue.full():
                try:
                    result_queue.get_nowait()
                except:
                    pass
            try:
                result_queue.put((frame, None), block=False)
            except:
                pass
            continue
        
        # YOLO Inference
        results = model(frame, conf=0.5, verbose=False, device='cpu')  # GPU varsa 'cuda' yap
        
        # Sonuçları işle
        temp_boxes = []
        temp_names = []
        
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                name = model.names[cls]
                conf = float(box.conf[0])
                
                label = f"{name} {conf:.1f}"
                temp_boxes.append((x1, y1, x2, y2, label))
                temp_names.append(name)
        
        # Web arayüzü için güncelle
        with state_lock:
            app_state["detections"] = list(set(temp_names))
        
        # Result queue'ya at
        if result_queue.full():
            try:
                result_queue.get_nowait()
            except:
                pass
        try:
            result_queue.put((frame, temp_boxes), block=False)
        except:
            pass
    
    print(">>> INFERENCE THREAD SONLANDI <<<")


def display_thread():
    """
    THREAD 3: Sonuçları alır ve ekranda gösterir
    Bu thread sadece görüntülemeye odaklanır
    """
    print(">>> DISPLAY THREAD BAŞLATILDI <<<")
    
    prev_time = time.time()
    frame_count = 0
    fps_calc = 0
    last_boxes = []
    
    while not stop_event.is_set():
        try:
            frame, boxes = result_queue.get(timeout=0.5)
        except:
            continue
        
        # FPS Hesaplama
        frame_count += 1
        now = time.time()
        if now - prev_time >= 1.0:
            fps_calc = frame_count
            frame_count = 0
            prev_time = now
            
            with state_lock:
                app_state["fps"] = fps_calc
        
        # Box'ları güncelle (varsa)
        if boxes is not None:
            last_boxes = boxes
        
        # Çizim
        for (x1, y1, x2, y2, label) in last_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 255, 0), 2)
        
        # FPS göster
        cv2.putText(frame, f"FPS: {fps_calc}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Göster
        cv2.imshow("YOLOv8 Multi-Thread", frame)
        
        # 'q' ile çıkış
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break
    
    cv2.destroyAllWindows()
    print(">>> DISPLAY THREAD SONLANDI <<<")


def vision_worker():
    """
    Ana worker - Tüm thread'leri başlatır ve yönetir
    """
    global app_state
    
    # Event'i temizle
    stop_event.clear()
    
    # Queue'ları temizle
    while not frame_queue.empty():
        try:
            frame_queue.get_nowait()
        except:
            break
    while not result_queue.empty():
        try:
            result_queue.get_nowait()
        except:
            break
    
    print("\n>>> SİSTEM BAŞLATILIYOR <<<")
    
    with state_lock:
        app_state["status"] = "BAŞLATILIYOR..."
    
    # 3 Thread başlat
    t1 = threading.Thread(target=frame_capture_thread, daemon=True)
    t2 = threading.Thread(target=inference_thread, daemon=True)
    t3 = threading.Thread(target=display_thread, daemon=True)
    
    t1.start()
    time.sleep(0.2)  # Kameranın açılmasını bekle
    t2.start()
    t3.start()
    
    with state_lock:
        app_state["status"] = "AKTİF ÇALIŞIYOR"
    
    # Thread'lerin bitmesini bekle
    t3.join()  # Display thread ana kontrol
    stop_event.set()  # Diğerlerini durdur
    t1.join(timeout=2)
    t2.join(timeout=2)
    
    # Temizlik
    with state_lock:
        app_state["is_running"] = False
        app_state["status"] = "DURDURULDU"
        app_state["fps"] = 0
        app_state["detections"] = []
    
    print(">>> İŞLEM SONLANDIRILDI <<<\n")


# --- FLASK ENDPOINTLERİ ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/control', methods=['POST'])
def control():
    """Webden gelen Başlat/Durdur emri"""
    cmd = request.json.get('command')
    
    with state_lock:
        is_running = app_state["is_running"]

    if cmd == 'start' and not is_running:
        with state_lock:
            app_state["is_running"] = True
        # Thread başlat (Flask bloklanmaz)
        threading.Thread(target=vision_worker, daemon=True).start()
        
    elif cmd == 'stop' and is_running:
        stop_event.set()
        with state_lock:
            app_state["is_running"] = False
            
    return jsonify({"msg": "OK"})

@app.route('/data')
def get_data():
    """Web arayüzü sürekli burayı okur"""
    with state_lock:
        return jsonify(app_state)

if __name__ == '__main__':
    print("=" * 60)
    print("YOLO MULTI-THREAD OPTİMİZE SİSTEM")
    print("=" * 60)
    print("Tarayıcıda: http://localhost:5000")
    print("Kamera penceresinde 'q' tuşu ile kapatabilirsiniz")
    print("=" * 60)
    
    # Debug=False, Threading=True
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)