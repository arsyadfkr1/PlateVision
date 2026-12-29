# PlateVision — Sistem Deteksi & Pengenalan Plat Nomor Kendaraan Indonesia

**PlateVision** adalah aplikasi *Automatic Number Plate Recognition (ANPR)* berbasis web untuk mendeteksi lokasi plat nomor kendaraan Indonesia dan membaca karakter huruf/angkanya secara otomatis dari **gambar**, **rekaman video (`.mp4`)**, maupun **live kamera webcam**.

![Flayer PlateVision](flayer_platevision.jpg)

---

## Fitur Utama

- **Deteksi Foto & Visualisasi *Before–After* OpenCV:** Menampilkan *crop* plat asli berdampingan dengan citra hasil preprocessing (`Resize Bicubic → Grayscale → CLAHE → Bilateral Filter`) sebelum dibaca oleh EasyOCR, lengkap dengan **Sample Gallery 1-klik**.
- **Deteksi Video (`.mp4` / `.mov` / `.avi`):** Mengambil sampel frame secara berkala, merekap plat nomor unik tanpa duplikasi, dan menampilkan cuplikan *keyframes* beranotasi beserta stempel waktunya.
- **Live Kamera Webcam:** Pemindaian langsung (*Capture & Deteksi* atau *Auto-Scan*) dengan *overlay* kotak deteksi.
- **Klasifikasi Asal Wilayah & Warna Plat Indonesia:**
  - *Regex post-processing* untuk memperbaiki kesalahan baca karakter (`O`/`0`, `I`/`1`, `S`/`5`, `B`/`8`) dan mengabaikan angka masa berlaku kecil.
  - Kamus kode wilayah Indonesia (misal `BE` → Lampung, `B` → DKI Jakarta, `D` → Bandung).
  - Klasifikasi warna dasar plat via ruang warna **HSV** (Hitam/Putih Pribadi, Merah Dinas, Kuning Angkutan Umum).
- **Halaman Evaluasi Model & Dataset:** Menampilkan ringkasan bobot `models/best.pt`, split dataset (`Train / Valid / Test`), serta 4 grafik evaluasi hasil *training* YOLOv8 (`results.png`, `confusion_matrix.png`, `BoxPR_curve.png`, `BoxF1_curve.png`).
- **Dashboard Riwayat Log:** Ringkasan KPI (*Total Terdeteksi, Rata-rata OCR, Wilayah Terbanyak, Pribadi vs Dinas/Umum*), pencarian & filter jenis plat, **Export CSV**, dan **Cetak Laporan PDF**.
- **UI/UX Modern:** Mendukung tema **Light / Dark Mode** dan animasi *scanner* saat memproses gambar/video.

---

## Arsitektur Pipeline

```text
Input (Foto / Video MP4 / Live Kamera)
   │
   ▼
[1] YOLOv8 Custom (models/best.pt)   ──► Lokalisasi bounding box plat nomor
   │
   ▼
[2] OpenCV Preprocessing             ──► Resize, Grayscale, CLAHE, Bilateral Filter
   │
   ▼
[3] EasyOCR                          ──► Ekstraksi karakter huruf & angka
   │
   ▼
[4] Regex & HSV Color Classifier     ──► Format plat, asal wilayah, & jenis plat
   │
   ▼
Dashboard Web & Riwayat Log (CSV / PDF)
```

---

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, OpenCV, Ultralytics YOLOv8, EasyOCR, NumPy
- **Frontend:** HTML5, CSS3 (Light/Dark Theme), Vanilla JavaScript (ES6+)
- **Dataset:** `License-Plate-Indonesia` (v2 YOLOv8 format — 1.319 gambar: 1.098 Train, 167 Valid, 54 Test, 1 kelas `plate`)

---

## Struktur Folder

```text
PROJEK KOMPUTER VISION/
├── models/
│   └── best.pt                  # Bobot custom YOLOv8 hasil training
├── eval/
│   ├── results.png              # Kurva loss, precision, recall, mAP
│   ├── confusion_matrix.png     # Matriks evaluasi deteksi
│   ├── BoxPR_curve.png          # Precision-Recall curve
│   └── BoxF1_curve.png          # F1-Confidence curve
├── samples/                     # Contoh foto siap uji 1-klik
├── server.py                    # Backend FastAPI (ANPR, Video, Eval, Samples)
├── plate_utils.py               # Preprocessing OpenCV, HSV warna, Regex wilayah
├── train_plate_yolov8.py        # Skrip training YOLOv8
├── index.html                   # Antarmuka web 6 halaman
├── style.css                    # Styling responsif Light/Dark Mode & print PDF
├── app.js                       # Logika frontend & riwayat log
├── start_anpr.bat               # Skrip cepat jalankan server di Windows
├── requirements.txt             # Daftar dependensi Python
└── flayer_platevision.jpg       # Flayer ringkasan proyek
```

---

## Cara Instalasi & Menjalankan

1. **Install dependensi Python:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Jalankan aplikasi:**
   - **Windows (mudah):** Klik ganda `start_anpr.bat`.
   - **Atau via terminal:**
     ```bash
     python server.py
     ```
3. **Buka di browser:**
   ```text
   http://127.0.0.1:8001
   ```
