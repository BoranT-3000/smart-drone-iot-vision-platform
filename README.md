# Drone Multi-Project Workspace

Bu repo, `drone` ana klasoru altinda 3 farkli Python projesi icerir:

1. `web_app/` -> Flask tabanli web panel
2. `simple_terminal/` -> Basit terminal uygulamasi
3. `termus_maxiumus/` -> Gelismis terminal uygulamasi

`app.py` artik kokte degil, `web_app/app.py` altindadir.

## Klasor yapisi

```text
drone/
├─ web_app/
├─ simple_terminal/
├─ termus_maxiumus/
├─ models/                # Ortak model klasoru
└─ yolov8n.pt             # Ortak varsayilan YOLO modeli
```

## On kosullar

- Python 3.10+ (onerilen: 3.12)
- `uv` (paket ve ortam yonetimi)
- Kamera kullanimi icin OpenCV destekli sistem
- MQTT kullanacaksaniz bir broker (orn: Mosquitto)

## UV yoksa kurulum

Linux / macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://astral.sh/uv/install.ps1 | iex
```

Kurulumdan sonra yeni terminal acip dogrulayin:

```bash
uv --version
```

## Ortam (venv) kurulum

Repo kokunden:

```bash
cd /home/boran/Desktop/drone
uv venv .venv
source .venv/bin/activate
```

Not: Tek bir `.venv` ile 3 projeyi birlikte calistirabilirsiniz.

## Hizli baslangic

Sadece gerekli oldugunuz projeye ait bagimliliklari kurup calistirin:

1. Web panel: `web_app/README.md`
2. Basit terminal: `simple_terminal/README.md`
3. Gelismis terminal: `termus_maxiumus/README.md`

## Calistirma komutlari

Repo kokunden:

```bash
uv run python web_app/app.py
uv run python simple_terminal/terminal.py
uv run python termus_maxiumus/termux.py
```

## Tum projeler icin tek seferde paket kurulum (opsiyonel)

Tek bir ortamda 3 projeyi de calistiracaksaniz:

```bash
uv pip install flask flask-socketio flask-session opencv-python ultralytics numpy pandas colorama paho-mqtt groq requests PyPDF2 faiss-cpu langchain-text-splitters langchain-community sentence-transformers google-generativeai matplotlib duckduckgo-search youtube-transcript-api beautifulsoup4
```

## Pip fallback (UV kullanmayacaksaniz)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Sonra ilgili proje README'sindeki paketleri `pip install ...` ile kurabilirsiniz.

## Docker ile calistirma

Bu repo icin tek bir `Dockerfile` kullanilir, ancak icinde 3 farkli build target vardir:

- `web_app` (varsayilan servis)
- `simple_terminal` (profil ile)
- `termus_maxiumus` (profil ile)

### 1) Web paneli baslat (onerilen varsayilan)

```bash
docker compose up --build -d
```

Ardindan:

- Web UI: `http://localhost:5000`
- MQTT broker: `localhost:1883`

Log izlemek icin:

```bash
docker compose logs -f web_app
```

### 2) CLI uygulamalarini calistir (opsiyonel)

Simple terminal:

```bash
docker compose --profile simple_terminal run --rm simple_terminal
```

Termus Maxiumus:

```bash
docker compose --profile termus_maxiumus run --rm termus_maxiumus
```

### 3) Durdurma / kaldirma

```bash
docker compose down
```

Volume'lari da silmek isterseniz:

```bash
docker compose down -v
```

### Notlar

- Docker image tabani: `python:3.12-slim` (Python 3.12.3 uyumlu seri).
- Terminal uygulamalarinda kamera erisimi icin gerekirse compose'a `devices` satiri ile `/dev/video0` map edilmelidir.
- Model dosyalari image icine gomulmez; compose tarafinda `./models` klasoru read-only baglanir.

## GitHub'a koymadan once

- API key ve gizli verileri temizleyin:
  - `web_app/state/app_state.json`
  - `simple_terminal/config/config.json`
  - `termus_maxiumus/config/system_config.json`
- Gerekirse model dosyalari icin Git LFS kullanin (`*.pt`, buyuk model dosyalari).
- Runtime state dosyalarini (log, pid, gecici json) repoya dahil etmeyin.
