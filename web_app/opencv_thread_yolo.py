import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO


def _atomic_write_json(path, data):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _safe_int(value, default=None):
    try:
        if isinstance(value, bool):
            return default
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
    except Exception:
        pass
    return default


def _resolve_model_path(model_key):
    if not model_key:
        return None
    if os.path.exists(model_key):
        return model_key
    candidate = os.path.join("models", model_key)
    if os.path.exists(candidate):
        return candidate
    return model_key


class MultiThreadCameraSystem:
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

    def get_state(self):
        return {
            "is_running": bool(self.is_running),
            "active_models": list(self.active_models),
            "fps": int(self.fps or 0),
            "detection_fps": int(self.detection_fps or 0),
            "detections": dict(self.detections or {}),
            "detection_count": int(self.detection_count or 0),
            "status": str(self.status or ""),
        }


_camera_system = MultiThreadCameraSystem()
_model_cache = {}
_model_cache_lock = threading.Lock()


def _get_or_load_model(model_key, inference_h, inference_w):
    with _model_cache_lock:
        if model_key in _model_cache:
            return _model_cache[model_key]

    model_path = _resolve_model_path(model_key)
    try:
        print(f"  → Model yükleniyor: {model_key} ({model_path})")
        model = YOLO(model_path)
        try:
            model.fuse()
        except Exception:
            pass

        dummy = np.zeros((inference_h, inference_w, 3), dtype=np.uint8)
        try:
            model.predict(dummy, verbose=False)
        except Exception:
            pass

        with _model_cache_lock:
            _model_cache[model_key] = model

        print(f"  ✓ Model hazır: {model_key}")
        return model
    except Exception as e:
        print(f"  ✗ Model yükleme hatası ({model_key}): {e}")
        return None


def _warmup_cap(cap, attempts=10, delay=0.05):
    """Kamera açıldıktan sonra frame almayı dener; başarısızsa False döner."""
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None:
            return True, frame
        time.sleep(delay)
    return False, None


def _open_capture(source, cfg):
    """VideoCapture aç (RTSP veya lokal). Çalışan bir frame gelene kadar fallback dener."""
    # RTSP
    if isinstance(source, str) and source.startswith("rtsp://"):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        except Exception:
            pass
        ok, frame = _warmup_cap(cap, attempts=20, delay=0.1) if cap and cap.isOpened() else (False, None)
        if ok:
            return cap, frame
        try:
            if cap: cap.release()
        except Exception:
            pass
        return None, None

    # Lokal kamera fallback listesi: (backend, use_mjpg)
    attempts = [
        (cv2.CAP_V4L2, False),
        (cv2.CAP_V4L2, True),
        (cv2.CAP_ANY, False),
        (cv2.CAP_ANY, True),
        (None, False),
    ]

    for backend, use_mjpg in attempts:
        cap = None
        try:
            cap = cv2.VideoCapture(source, backend) if backend is not None else cv2.VideoCapture(source)
            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                continue

            # Ayarlar
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera_width"])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera_height"])
                cap.set(cv2.CAP_PROP_FPS, 60)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if use_mjpg:
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                except Exception:
                    pass

            ok, frame = _warmup_cap(cap, attempts=20, delay=0.05)
            if ok:
                return cap, frame

        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    return None, None


def _frame_capture_worker(instance_id, cfg):
    source = cfg["video_source"]
    cap = None
    try:
        print(f"[CAPTURE-{instance_id}] Thread başladı (source={source})")

        cap, warmed_frame = _open_capture(source, cfg)

        if cap is None or not cap.isOpened():
            print(f"[CAPTURE-{instance_id}] ❌ HATA: Kamera açılamadı!")
            _camera_system.status = "HATA: Kamera açılamadı"
            _camera_system.stop_requested = True
            _camera_system.frame_ready.set()
            return

        try:
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"[CAPTURE-{instance_id}] Kamera açıldı: {actual_w}x{actual_h} (fps={actual_fps})")
        except Exception:
            pass

        # İlk frame varsa paylaş
        if warmed_frame is not None:
            with _camera_system.frame_lock:
                _camera_system.current_frame = warmed_frame
                _camera_system.frame_count += 1
            _camera_system.frame_ready.set()

        frame_count = 0
        fps_time = time.time()
        last_good_frame = time.time()
        last_reopen_try = 0.0
        reopen_attempts = 0
        consecutive_fail = 0
        while not _camera_system.stop_requested:
            ret, frame = cap.read()
            if not ret or frame is None:
                now = time.time()
                consecutive_fail += 1

                if consecutive_fail > 50:
                    print(f"[CAPTURE-{instance_id}] ❌ HATA: Frame okunamıyor, durduruluyor.")
                    _camera_system.status = "HATA: Frame okunamıyor"
                    _camera_system.stop_requested = True
                    _camera_system.frame_ready.set()
                    break

                if now - last_good_frame > 2.0 and now - last_reopen_try > 1.0:
                    reopen_attempts += 1
                    last_reopen_try = now
                    print(f"[CAPTURE-{instance_id}] ⚠ Frame gelmiyor, yeniden bağlanılıyor... (try={reopen_attempts})")
                    _camera_system.status = "KAMERA: yeniden bağlanılıyor..."

                    try:
                        cap.release()
                    except Exception:
                        pass

                    cap, warmed_frame = _open_capture(source, cfg)
                    if cap is None or not cap.isOpened():
                        if reopen_attempts >= 3:
                            print(f"[CAPTURE-{instance_id}] ❌ HATA: Kamera yeniden açılamadı!")
                            _camera_system.status = "HATA: Kamera yeniden açılamadı"
                            _camera_system.stop_requested = True
                            _camera_system.frame_ready.set()
                            break
                    else:
                        try:
                            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            actual_fps = cap.get(cv2.CAP_PROP_FPS)
                            print(f"[CAPTURE-{instance_id}] ✓ Yeniden açıldı: {actual_w}x{actual_h} (fps={actual_fps})")
                        except Exception:
                            pass
                        last_good_frame = now
                        consecutive_fail = 0
                        if warmed_frame is not None:
                            with _camera_system.frame_lock:
                                _camera_system.current_frame = warmed_frame
                                _camera_system.frame_count += 1
                            _camera_system.frame_ready.set()

                time.sleep(0.01)
                continue

            if frame.shape[1] != cfg["camera_width"] or frame.shape[0] != cfg["camera_height"]:
                frame = cv2.resize(frame, (cfg["camera_width"], cfg["camera_height"]))

            with _camera_system.frame_lock:
                _camera_system.current_frame = frame
                _camera_system.frame_count += 1
            _camera_system.frame_ready.set()
            last_good_frame = time.time()
            consecutive_fail = 0

            frame_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                _camera_system.fps = frame_count
                frame_count = 0
                fps_time = now
    finally:
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        print(f"[CAPTURE-{instance_id}] Thread durdu")


def _model_inference_worker(model_key, model_color, instance_id, cfg):
    print(f"[MODEL-{model_key}-{instance_id}] Thread başladı")

    model = _get_or_load_model(model_key, cfg["inference_height"], cfg["inference_width"])
    if model is None:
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
            frame = _camera_system.current_frame
            last_frame_id = current_frame_id

        if cfg["skip_frames"] > 0:
            skip_counter += 1
            if skip_counter <= cfg["skip_frames"]:
                continue
            skip_counter = 0

        inference_frame = cv2.resize(frame, (cfg["inference_width"], cfg["inference_height"]))

        try:
            results = model.predict(
                inference_frame,
                conf=cfg["confidence"],
                verbose=False,
                max_det=cfg["max_det"],
            )

            boxes = []
            detected_classes = []

            scale_x = cfg["camera_width"] / cfg["inference_width"]
            scale_y = cfg["camera_height"] / cfg["inference_height"]

            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    cls = int(box.cls[0])
                    name = model.names[cls]
                    conf = float(box.conf[0])

                    boxes.append({
                        "x1": int(x1 * scale_x),
                        "y1": int(y1 * scale_y),
                        "x2": int(x2 * scale_x),
                        "y2": int(y2 * scale_y),
                        "label": f"{model_key.replace('.pt', '')}: {name} {conf:.2f}",
                        "color": model_color,
                        "class": name,
                        "conf": conf,
                    })
                    detected_classes.append(name)

            with _camera_system.results_lock:
                _camera_system.model_results[model_key] = {
                    "boxes": boxes,
                    "classes": list(set(detected_classes)),
                    "count": len(boxes),
                    "fps": model_fps,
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

    print(f"[MODEL-{model_key}-{instance_id}] Thread durdu")


def _display_worker(instance_id, cfg):
    window_name = "DRONE Vision - Multi-Model"
    print(f"[DISPLAY-{instance_id}] Pencere açılıyor: {window_name}")

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, cfg["camera_width"], cfg["camera_height"])
    except Exception as e:
        print(f"[DISPLAY-{instance_id}] ❌ OpenCV pencere açılamadı: {e}")
        _camera_system.status = "HATA: OpenCV pencere açılamadı"
        _camera_system.stop_requested = True
        _camera_system.frame_ready.set()
        return

    frame_count = 0
    fps_time = time.time()
    display_fps = 0

    start_wait = time.time()
    while _camera_system.current_frame is None and not _camera_system.stop_requested:
        if time.time() - start_wait > 20:
            print(f"[DISPLAY-{instance_id}] ❌ Timeout: Frame gelmedi!")
            _camera_system.stop_requested = True
            _camera_system.frame_ready.set()
            break

        blank = np.zeros((cfg["camera_height"], cfg["camera_width"], 3), dtype=np.uint8)
        status_text = _camera_system.status or "Kamera baslatiliyor..."
        cv2.putText(blank, status_text[:60], (50, cfg["camera_height"] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        try:
            cv2.imshow(window_name, blank)
            key = cv2.waitKey(100) & 0xFF
        except Exception as e:
            print(f"[DISPLAY-{instance_id}] ❌ OpenCV imshow/waitKey hatası: {e}")
            _camera_system.stop_requested = True
            _camera_system.frame_ready.set()
            break
        if key in [ord("q"), 27]:
            _camera_system.stop_requested = True
            _camera_system.frame_ready.set()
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
            detection_fps_sum += result.get("fps", 0)

            for box in result.get("boxes", []):
                x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                color = box["color"]
                label = box["label"]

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
                detections_dict[model_key] = result.get("classes", [])
            _camera_system.detections = detections_dict

            _camera_system.status = f"ÇALIŞIYOR - {display_fps} FPS"

        fps_color = (0, 255, 0) if display_fps >= 30 else (0, 165, 255) if display_fps >= 20 else (0, 0, 255)
        cv2.putText(display_frame, f"Display: {display_fps} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        cv2.putText(display_frame, f"Camera: {_camera_system.fps} FPS", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        y_offset = 85
        for model_key, result in all_results.items():
            model_fps = result.get("fps", 0)
            model_cnt = result.get("count", 0)
            text = f"{model_key}: {model_fps} FPS ({model_cnt} obj)"
            cv2.putText(display_frame, text, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 22

        cv2.putText(display_frame, f"Total: {total_detections} detections", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.putText(display_frame, "Press 'Q' or 'ESC' to exit",
                    (10, cfg["camera_height"] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        try:
            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1) & 0xFF
        except Exception as e:
            print(f"[DISPLAY-{instance_id}] ❌ OpenCV imshow/waitKey hatası: {e}")
            _camera_system.stop_requested = True
            _camera_system.frame_ready.set()
            break
        if key in [ord("q"), 27]:
            _camera_system.stop_requested = True
            _camera_system.frame_ready.set()
            break

    try:
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
    except Exception:
        pass

    print(f"[DISPLAY-{instance_id}] Pencere kapatıldı")


def _fast_vision_cleanup(instance_id):
    print(f"\n[CLEANUP-{instance_id}] Temizlik yapılıyor...")

    _camera_system.stop_requested = True
    _camera_system.frame_ready.set()

    for t in list(_camera_system.threads):
        if t.is_alive():
            t.join(timeout=2.0)

    _camera_system.is_running = False
    _camera_system.status = "DURDURULDU"
    _camera_system.fps = 0
    _camera_system.detection_fps = 0
    _camera_system.detection_count = 0
    _camera_system.model_results = {}
    _camera_system.threads = []

    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except Exception:
        pass

    print(f"[CLEANUP-{instance_id}] Tamamlandı\n")


def fast_vision_start(model_keys, cfg):
    if _camera_system.is_running:
        _camera_system.stop_requested = True
        _camera_system.frame_ready.set()
        _fast_vision_cleanup(_camera_system.current_instance_id or 0)

    _camera_system.reset()
    instance_id = _camera_system.get_new_instance_id()
    _camera_system.current_instance_id = instance_id

    if not model_keys:
        _camera_system.status = "HATA: Model seçilmedi"
        return False

    _camera_system.is_running = True
    _camera_system.active_models = list(model_keys)
    _camera_system.status = "BAŞLATILIYOR..."

    print("\n" + "=" * 70)
    print(f"🚀 ULTRA-FAST MULTI-THREAD CAMERA (Instance #{instance_id})")
    print("=" * 70)
    print(f"📹 Kamera: {cfg['video_source']}")
    print(f"📐 Çözünürlük: {cfg['camera_width']}x{cfg['camera_height']}")
    print(f"🔍 Inference: {cfg['inference_width']}x{cfg['inference_height']}")
    print(f"🧠 Modeller ({len(model_keys)} adet):")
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
        args=(instance_id, cfg),
        daemon=True,
        name=f"Capture-{instance_id}",
    )
    capture_thread.start()
    _camera_system.threads.append(capture_thread)

    time.sleep(0.3)
    if _camera_system.stop_requested:
        _fast_vision_cleanup(instance_id)
        return False

    for i, model_key in enumerate(model_keys):
        color = colors[i % len(colors)]
        model_thread = threading.Thread(
            target=_model_inference_worker,
            args=(model_key, color, instance_id, cfg),
            daemon=True,
            name=f"Model-{model_key}-{instance_id}",
        )
        model_thread.start()
        _camera_system.threads.append(model_thread)

    time.sleep(0.5)
    _camera_system.status = "AKTİF"

    _display_worker(instance_id, cfg)
    _fast_vision_cleanup(instance_id)
    return True


def _load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f) or {}
    return cfg


def _build_cfg(raw_cfg):
    source = raw_cfg.get("video_source", 0)
    if isinstance(source, str):
        source = source.strip()
        if source.isdigit():
            source = int(source)
    skip_frames = _safe_int(raw_cfg.get("skip_frames"), 1)
    if skip_frames is None:
        skip_frames = 1
    skip_frames = max(0, skip_frames)
    cfg = {
        "video_source": source,
        "camera_width": _safe_int(raw_cfg.get("camera_width"), 640) or 640,
        "camera_height": _safe_int(raw_cfg.get("camera_height"), 480) or 480,
        "inference_width": _safe_int(raw_cfg.get("inference_width"), 320) or 320,
        "inference_height": _safe_int(raw_cfg.get("inference_height"), 320) or 320,
        "confidence": float(raw_cfg.get("confidence", 0.45)),
        "max_det": _safe_int(raw_cfg.get("max_det"), 30) or 30,
        "skip_frames": skip_frames,
    }
    return cfg


def main():
    parser = argparse.ArgumentParser(description="OpenCV + YOLO worker (multi-thread)")
    parser.add_argument("--config", required=True, help="Config JSON path")
    parser.add_argument("--state", required=True, help="State JSON path")
    args = parser.parse_args()

    state_path = os.path.abspath(args.state)
    cfg_path = os.path.abspath(args.config)

    def write_state(extra=None):
        state = _camera_system.get_state()
        state.update({
            "pid": os.getpid(),
            "instance_id": int(_camera_system.current_instance_id or 0),
            "last_update": datetime.now().isoformat(),
        })
        if extra:
            state.update(extra)
        _atomic_write_json(state_path, state)

    def handle_signal(signum, _frame):
        print(f"[SIGNAL] {signum} alındı, durduruluyor...")
        _camera_system.stop_requested = True
        _camera_system.frame_ready.set()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    writer_stop = threading.Event()

    def writer_loop():
        while not writer_stop.is_set():
            try:
                write_state()
            except Exception:
                pass
            time.sleep(0.5)

    writer_thread = threading.Thread(target=writer_loop, daemon=True, name="StateWriter")
    writer_thread.start()

    try:
        raw_cfg = _load_config(cfg_path)
        models = raw_cfg.get("models") or raw_cfg.get("active_models") or []
        if isinstance(models, str):
            models = [m.strip() for m in models.split(",") if m.strip()]
        cfg = _build_cfg(raw_cfg)

        _camera_system.status = "BAŞLATILIYOR..."
        write_state({"status": _camera_system.status, "active_models": list(models)})

        ok = fast_vision_start(models, cfg)
        if not ok and not _camera_system.stop_requested:
            _camera_system.status = "HATA"
    except Exception:
        _camera_system.status = "HATA"
        try:
            write_state({"status": "HATA", "error": traceback.format_exc()})
        except Exception:
            pass
        raise
    finally:
        _camera_system.stop_requested = True
        _camera_system.is_running = False
        if _camera_system.status != "HATA":
            _camera_system.status = "DURDURULDU"
        try:
            write_state()
        except Exception:
            pass
        writer_stop.set()
        writer_thread.join(timeout=1.0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        print(f"[FATAL] {e}")
        sys.exit(1)
