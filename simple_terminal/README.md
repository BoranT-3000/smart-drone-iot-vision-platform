# Simple Terminal (`simple_terminal`)

Bu klasor, menulu ve daha sade bir terminal uygulamasidir.

## Ne yapar?

- Kamera acip YOLO tespiti yapar
- MQTT sensor verilerini dinler ve DB'ye yazar
- Groq AI ile metin sohbeti
- Sensor verisi istatistik ve CSV export
- Temel model yonetimi

## Onemli dosyalar

- `simple_terminal/terminal.py`: Ana terminal uygulamasi
- `simple_terminal/config/config.json`: Ana ayarlar
- `simple_terminal/database/sensor_data.db`: Sensor veritabani
- `simple_terminal/exports/`: CSV ciktilari
- `simple_terminal/logs/`: Loglar
- `simple_terminal/charts/`: Grafik ciktilari
- `simple_terminal/models/`: Ortak `../models` klasorune symlink

## Kurulum (uv)

Repo kokunden:

```bash
cd /home/boran/Desktop/drone
uv venv .venv
source .venv/bin/activate
```

Gerekli paketler:

```bash
uv pip install opencv-python ultralytics numpy pandas colorama paho-mqtt groq
```

## Calistirma

Repo kokunden:

```bash
uv run python simple_terminal/terminal.py
```

## Ana menu (ozet)

- `1`: Kamerayi baslat (YOLO + canli pencere)
- `2`: Kamera ayarlari
- `3`: Model yonetimi
- `4`: Veritabani istatistikleri
- `5`: CSV export
- `6`: AI sohbet (Groq)
- `7`: API key ayarlari
- `8`: MQTT ayarlari
- `0`: Cikis

## Konfigurasyon

- `simple_terminal/config/config.json` dosyasinda:
  - Kamera kaynagi
  - Model listesi
  - MQTT broker/port/topic
  - Groq API key/model

## Sorun giderme

- `ultralytics` yoksa YOLO acilmaz.
- MQTT baglanmiyorsa broker adresi ve portu kontrol edin.
- Kamera acilmiyorsa kaynak indeksini (`0`, `1`, `2`) degistirin.
- GitHub'a push etmeden once API key'i temizleyin.

