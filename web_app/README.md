# Web App (`web_app`)

Bu klasor, Flask + Socket.IO tabanli web panel projesidir.

## Ne yapar?

- Canli kamera goruntusu ve YOLO tespit
- Hizli kamera worker (`opencv_thread_yolo.py`) ile paralel tespit
- Dokuman yukleme ve FAISS tabanli arama
- AI sohbet (Groq ve opsiyonel Gemini)
- Web uzerinden model yonetimi
- MQTT sensor verisi entegrasyonu

## Onemli dosyalar

- `web_app/app.py`: Ana Flask uygulamasi
- `web_app/opencv_thread_yolo.py`: Ayrik hizli kamera worker process
- `web_app/templates/`: HTML sayfalari
- `web_app/smart_dashboard.db`: Ana SQLite veritabani
- `web_app/faiss_db/`: FAISS index + metadata
- `web_app/uploads/`: Yuklenen dosyalar ve modeller
- `web_app/camera_fast_config.json`: Hizli kamera ayarlari
- `web_app/state/app_state.json`: API key + aktif model + kamera + MQTT ayarlari

## Kurulum (uv)

Repo kokunden:

```bash
cd /home/boran/Desktop/drone
uv venv .venv
source .venv/bin/activate
```

Gerekli paketler:

```bash
uv pip install flask flask-socketio flask-session opencv-python ultralytics numpy paho-mqtt groq requests PyPDF2 faiss-cpu langchain-text-splitters langchain-community sentence-transformers
```

Opsiyonel ozellik paketleri:

```bash
uv pip install duckduckgo-search youtube-transcript-api beautifulsoup4 google-generativeai
```

## Calistirma

Repo kokunden:

```bash
uv run python web_app/app.py
```

Acilan adresler:

- `http://localhost:5000`
- `http://localhost:5000/camera`
- `http://localhost:5000/documents`
- `http://localhost:5000/chat`
- `http://localhost:5000/models`
- `http://localhost:5000/camera-fast`

## API ozet

Ana endpoint gruplari:

- Sistem bilgisi: `/api/system-info`
- MQTT ayarlari: `/api/mqtt-config`, `/api/mqtt-reconnect`
- Kamera yonetimi: `/api/camera/*`
- YOLO model yonetimi: `/api/yolo-model*`
- AI ayarlari ve modeller: `/api/ai-*`
- Dokuman/FAISS: `/api/document-*`, `/api/faiss-*`, `/api/search-documents`
- Chat session: `/api/chat-session*`
- Hizli kamera: `/api/camera-fast/*`

Socket olaylari:

- `send_message`

## Konfigurasyon notlari

- Varsayilan port: `5000`
- Kamera kaynagi: `web_app/camera_source.json`
- Fast worker durumu: `web_app/camera_fast_state.json`
- Embedding modeli env ile override edilebilir:

```bash
export HF_EMBED_MODEL=models/hf/paraphrase-multilingual-MiniLM-L12-v2
```

## Sorun giderme

- `cv2` acilmiyorsa sistemde kamera erisim izinlerini kontrol edin.
- RTSP gecikmesi varsa `camera-fast` sayfasini kullanin.
- `faiss` import sorunu varsa `faiss-cpu` kurulumunu tekrar edin.
- API key'leri repoya plain text koymayin.
