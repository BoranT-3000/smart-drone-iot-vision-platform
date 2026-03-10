# Termus Maxiumus (`termus_maxiumus`)

Bu klasor, en kapsamli terminal uygulamasidir.

## Ne yapar?

- Coklu kamera kaynagi yonetimi
- Coklu custom YOLO model yonetimi
- Paralel inference
- MQTT sensor toplama ve kayit
- Veri gorsellestirme ve export
- Groq + Gemini tabanli AI sohbet secimi
- Kamera teshis/sorun giderme yardimcilari

## Onemli dosyalar

- `termus_maxiumus/termux.py`: Ana gelismis terminal uygulamasi
- `termus_maxiumus/config/system_config.json`: AI + MQTT ayarlari
- `termus_maxiumus/config/camera_sources.json`: Kamera kaynaklari (ilk calismada olusabilir)
- `termus_maxiumus/models/custom_models.json`: Custom model kayitlari
- `termus_maxiumus/database/sensor_data.db`: Sensor veritabani
- `termus_maxiumus/charts/`: Grafik ciktilari
- `termus_maxiumus/logs/`: Loglar

## Kurulum (uv)

Repo kokunden:

```bash
cd /home/boran/Desktop/drone
uv venv .venv
source .venv/bin/activate
```

Gerekli paketler:

```bash
uv pip install opencv-python ultralytics numpy pandas colorama paho-mqtt groq google-generativeai matplotlib
```

## Calistirma

Repo kokunden:

```bash
uv run python termus_maxiumus/termux.py
```

## Ana menu (ozet)

- `1`: Kamera yonetimi
- `2`: Custom model ekle
- `3`: Custom modelleri listele
- `4`: Custom model sil
- `5`: Custom model ayarlari
- `6`: Model etkin/devre disi
- `7`: YOLO inference baslat
- `8`: AI sohbet
- `9`: Sensor verisi goster
- `10`: Grafik olustur
- `11`: Veri disa aktar
- `12`: AI ayarlari
- `13`: MQTT ayarlari
- `14`: Kamera sorun giderme
- `0`: Cikis

## Konfigurasyon

- `system_config.json`:
  - `groq.api_key`
  - `gemini.api_key`
  - `mqtt.broker`, `mqtt.port`, `mqtt.topic`
  - `ai_chat.default_model`
- `camera_sources.json`:
  - RTSP veya lokal kamera listesi
- `custom_models.json`:
  - Model path, confidence, IOU, durum

## Sorun giderme

- Gemini ozellikleri icin `google-generativeai` zorunlu.
- Matplotlib yoksa grafik olusturma kapali olur.
- Kamera acilmiyorsa menudeki teshis aracini (`14`) kullanin.
- API key dosyalarini GitHub'a plain text koymayin.
