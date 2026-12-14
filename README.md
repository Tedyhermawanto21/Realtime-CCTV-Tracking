# Real-Time CCTV Object Detection & Live Multi-Object Tracking

**Portfolio Machine Learning & Computer Vision — Tedy Hermawanto**

- **Live Web App:** https://cctv-live-tracking.vercel.app
- **Portfolio Showcase:** https://tedyhermawanto.my.id/project/12

Aplikasi web **Next.js + ONNX Runtime Web (WebGPU / WASM SIMD)** yang menjalankan model **YOLO11** hasil *fine-tuning* khusus sudut kamera CCTV secara **100% real-time di browser pengguna** (tanpa backend GPU server), lengkap dengan stream publik **ATCS Dishub Indonesia (HLS `.m3u8`)**, pelacakan multi-objek, *Road ROI Polygon Masking*, dan *Virtual Line-Crossing Counter*.

---

## Fitur Utama

- **100% Client-Side Inference (WebGPU / WASM SIMD)** — Inferensi langsung di GPU/CPU browser memakai `onnxruntime-web` tanpa mengirim video ke server eksternal.
- **4-Model Real-Time Switcher** — Pilih langsung dari UI antara:
  1. **`v6-Fast Smooth CCTV (YOLO11s · 640px, 36.2 MB)`** *(Default)* — 5.3× lebih ringan di WebGPU dengan perbaikan taksonomi `LCV → car` agar MPV/angkot/minivan tidak terdeteksi `truck`.
  2. **`v6 Safe-City CCTV Max (YOLO11m · 832px, 76.8 MB)`** — Akurasi tertinggi (`mAP@50 = 86.2%`, `mAP@50-95 = 71.2%`).
  3. **`v5 Balanced 7-Cam ATCS (YOLO11s · 960px, 38.1 MB)`** — Iterasi VisDrone + 7 ATCS + Median-BG.
  4. **`v1 Ultra-Fast (YOLO11n · 640px, 10.7 MB)`** — Mode paling ringan untuk perangkat mobile / CPU.
- **0-Lag Sync Frame Rendering** — Mengambil *snapshot* frame video lalu merender video dan bounding box secara atomik pada satu `<canvas>`, menghilangkan masalah bounding box tertinggal saat FPS rendah.
- **Road ROI Polygon Masking** — Poligon badan jalan per kamera (dengan deteksi titik kontak tanah bawah kendaraan) untuk mengeliminasi *false positive* kios, pohon, tiang, dan *timestamp* di pinggir frame.
- **Auto Day / Night Vision Boost** — Mendeteksi rata-rata luminansi frame secara otomatis; Gamma LUT (`0.58`) hanya aktif saat kondisi gelap/malam (`meanLuma < 72`), sedangkan siang hari tampil natural.
- **Multi-Object IoU Tracker & Line-Crossing Counter** — ID persisten (`#ID`), jejak lintasan (*trails*), serta penghitung kendaraan lintas garis untuk 6 kelas (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`).
- **Live Indonesian Public CCTV Proxy (`/api/cctv-proxy`)** — Proxy HLS `.m3u8` aman untuk 7 kamera publik (Bandung Batununggal, Buahbatu, Pahlawan, Samsat; Palembang BKB; Cianjur Alun-Alun; Denpasar Ahmad Yani), plus dukungan Custom URL `.m3u8`, Webcam, dan fallback video overhead otomatis.

---

## Progres Eksperimen Model (`v0 → v6 → v6-Fast`)

Dilatih di **Google Colab Pro (NVIDIA Tesla T4)** dengan evaluasi jujur tanpa *data leakage*:

| Iterasi Model | Arsitektur & Dataset | Val Set | Precision | Recall | **mAP@50** | **mAP@50-95** | Ukuran ONNX |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v0 — Baseline** | `YOLO11n @ 640px` · Pre-trained COCO | VisDrone Val | `77.8%` | `14.9%` | — | — | — |
| **v1 — Fast Fine-Tune** | `YOLO11n @ 640px` · 1.5k imgs · 15 ep | VisDrone Val | `41.8%` | `33.5%` | `30.6%` | `16.3%` | `10.7 MB` |
| **v2 — High-Res Upgrade** | `YOLO11s @ 960px` · 3.0k imgs · 20 ep | VisDrone Val | `55.9%` | `49.6%` | `49.9%` | `29.4%` | `38.1 MB` |
| **v3 — Day+Night ATCS** | `YOLO11s @ 960px` · +112 ATCS + Night/Rain | VisDrone Val | `63.4%` | `47.5%` | `51.6%` | `30.6%` | `38.1 MB` |
| **v4 — Rider-Cleaned** | `YOLO11s @ 960px` · 3.0k + 332 ATCS + Rider Clean | VisDrone Val | `61.4%` | `50.5%` | `53.1%` | `32.3%` | `38.1 MB` |
| **v5 — 7-Cam Hard-Neg** | `YOLO11s @ 960px` · 4.9k + 7 ATCS + Median-BG | VisDrone Val | `65.6%` | `51.7%` | `54.3%` | `33.2%` | `38.1 MB` |
| **v6 — Safe-City CCTV Max** | `YOLO11m @ 832px` · 4.6k BMD-45 + Night/Rain + COCO + 7 ATCS | **256-Cam BMD-45 Val** | **`82.4%`** | **`79.2%`** | **`86.2%`** | **`71.2%`** | `76.8 MB` |
| **v6-Fast (Default Web)** | `YOLO11s @ 640px` · 4.6k BMD-45 (`LCV→Car`) + 7 ATCS Siang | **256-Cam BMD-45 Val** | **`77.7%`** | **`74.1%`** | **`79.8%`** | **`64.0%`** | **`36.2 MB`** |

### Evaluasi Per-Kelas (Official Unseen 256-Cam Safe-City CCTV Val)

| Kelas | `v6-Fast` mAP@50 *(Default)* | `v6-Fast` P / R | `v6 Max` mAP@50 | `v6 Max` P / R |
| :--- | :---: | :---: | :---: | :---: |
| **`car`** | **`87.5%`** | `83.6%` / `85.7%` | **`90.3%`** | `84.1%` / `87.5%` |
| **`motorcycle`** | **`87.0%`** | `83.5%` / `80.2%` | **`89.1%`** | `84.3%` / `83.3%` |
| **`bus`** | **`84.1%`** | `84.2%` / `73.2%` | **`88.4%`** | `91.0%` / `75.8%` |
| **`person`** | **`76.7%`** | `76.5%` / `66.1%` | **`83.1%`** | `76.3%` / `74.5%` |
| **`bicycle`** | **`74.4%`** | `71.2%` / `74.2%` | **`83.2%`** | `78.8%` / `80.7%` |
| **`truck`** | **`68.8%`** | `67.3%` / `65.3%` | **`82.7%`** | `79.5%` / `73.6%` |

---

## Alur Data Cleaning & Preprocessing (v6 & v6-Fast)

1. **Multi-Source CCTV Harmonization** — Menyatukan 14 kelas `BMD-45` (CVPR'26 operational 1080p CCTV), `COCO val2017` street-traffic, dan 7 kamera ATCS Indonesia menjadi 6 kelas seragam (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`).
2. **Perbaikan Taksonomi `LCV → car` (`v6-Fast`)** — Memetakan kelas `8: LCV` (van/minivan/mobil boks ringan mirip GranMax & Angkot) ke `car`, sehingga hanya `5: Truck` kargo murni yang masuk kelas `truck`.
3. **Out-of-Domain Handling** — Objek `Three-wheeler` (bajaj/autorickshaw) di-*soft-blur* pada data latih sambil tetap mempertahankan ketajaman kendaraan lain di sekitarnya, dan dikeluarkan sepenuhnya dari set validasi.
4. **Rider-vs-Pedestrian Deduplication** — Menghapus kotak `person` yang menempel di atas motor/sepeda sehingga pejalan kaki murni tetap terdeteksi `person` dan pengendara motor terdeteksi utuh sebagai `motorcycle`.
5. **Dual-Teacher Consensus + Temporal Median-BG** — Auto-labeling frame ATCS Indonesia menggunakan konsensus `YOLO11x + YOLO11l` serta penyaringan hantu statis berbasis latar median temporal.
6. **Synthetic Night / Rain / Glare Augmentation** — Menambahkan 1.000 variasi gelap, *headlight bloom*, *motion blur*, dan kompresi HLS di atas label manusia terverifikasi.

---

## Struktur Proyek

```text
Realtime-CCTV-Tracking/
├── src/
│   ├── app/
│   │   ├── api/cctv-proxy/route.ts    # Proxy HLS (.m3u8 & .ts) untuk live CCTV ATCS Indonesia
│   │   ├── globals.css                # Styling global Tailwind CSS v4
│   │   ├── layout.tsx                 # Root layout & metadata Next.js
│   │   └── page.tsx                   # Halaman utama dashboard & ringkasan metrik model
│   ├── components/
│   │   └── LiveCCTVTracker.tsx        # Player HLS/Webcam, 0-Lag Sync Canvas, ROI, Tracker & UI kontrol
│   └── lib/
│       ├── cctv-config.ts             # Konfigurasi 4 model preset, 7 kamera ATCS, ROI poligon & tabel benchmark
│       └── yolo-engine.ts             # Engine ONNX Runtime Web (WebGPU/WASM), Auto Day/Night, NMS & IoU Tracker
├── scripts/
│   └── fetch-assets.mjs               # Otomatis unduh bobot .onnx, fallback .mp4 & copy runtime ORT WASM
├── notebooks/
│   ├── CCTV_YOLO11m_v6_Full_Training.ipynb  # Notebook Colab lengkap Model v6 (pre-rendered dengan plot & tabel)
│   ├── train_v6fast_yolo11s_640.py          # Script training & ONNX export Model v6-Fast (YOLO11s @ 640px)
│   └── train_v4_rider_dense_cctv.ipynb      # Notebook historis iterasi v4 (VisDrone + ATCS rider cleaning)
├── docs/
│   └── metrics/
│       ├── v6fast_summary.json        # Ringkasan metrik resmi Model v6-Fast (JSON)
│       └── v6_summary.json            # Ringkasan metrik resmi Model v6 Max (JSON)
├── next.config.ts                     # Header immutable cache untuk /models & /ort
├── package.json                       # Dependensi & script dev/build/fetch-assets
└── tsconfig.json                      # Konfigurasi TypeScript
```

---

## Menjalankan Secara Lokal

> **Catatan:** File bobot `.onnx` (`10–77 MB`) dan binary `ort-wasm` sengaja tidak disimpan di Git agar repo tetap ringan. Script `scripts/fetch-assets.mjs` akan mengunduh semuanya secara otomatis saat `npm run dev` atau `npm run build`.

```bash
# 1. Clone repository
git clone https://github.com/Tedyhermawanto21/Realtime-CCTV-Tracking.git
cd Realtime-CCTV-Tracking

# 2. Install dependensi
npm install

# 3. Jalankan dev server (otomatis mengunduh model ONNX & ORT WASM)
npm run dev
```

Buka `http://localhost:3000` di browser modern (Chrome/Edge dengan dukungan WebGPU direkomendasikan untuk FPS optimal).

---

## Deploy ke Vercel

Repository ini siap di-deploy langsung ke **Vercel** melalui GitHub Auto-Deploy atau Vercel CLI:

```bash
npx vercel --prod
```

Saat build di Vercel, `prebuild` (`node scripts/fetch-assets.mjs`) otomatis mengambil model ONNX dan menyalin runtime `onnxruntime-web` ke `public/ort/` sebelum `next build`.

---

## Tech Stack

- **AI / Computer Vision:** Ultralytics YOLO11 (`YOLO11s`, `YOLO11m`, `YOLO11n`), PyTorch, OpenCV, ONNX (`opset 17`), ONNX Runtime Web (`WebGPU` & `WASM SIMD`)
- **Frontend & Edge:** Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS v4, `hls.js`, Lucide Icons
- **Training & Deployment:** Google Colab Pro (Tesla T4), Vercel
