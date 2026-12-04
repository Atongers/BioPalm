# BioPalm Auth

Sistem autentikasi biometrik telapak tangan (*contactless palmprint authentication*) untuk Tugas Akhir Computer Vision. BioPalm Auth menggabungkan deteksi *Region of Interest* (ROI) berbasis **MediaPipe Hand Landmarker** (21 *landmarks*) dengan *pipeline* Pengolahan Citra Digital (PCD) klasik 6 tahap berbasis **OpenCV**, penyimpanan multi-sampel hingga 3 pose, inspektor *white-box* per tahap, serta fitur **Cross-Device Web Vault Unlocker** untuk membuka akses di laptop melalui pemindaian kamera ponsel.

---

## Fitur Utama

- **Akuisisi Contactless Fleksibel**: Mendukung *live webcam* dengan *temporal burst averaging* 5 frame untuk menekan *noise* sensor CMOS, kamera ponsel native (`capture="environment"`), unggah berkas gambar (`PNG`/`JPEG`/`WEBP`), serta mode *snapshot* untuk menguji ulang parameter *slider* pada frame yang sama.
- **Stage-0 Auto-ROI & Pipeline CV 6 Tahap**: Ekstraksi garis telapak tangan deterministik mulai dari pelurusan orientasi tangan (`mediapipe` dengan *fallback* otomatis ke `auto_palm`, `center_square`, dan `full`) hingga penipisan garis (*skeletonization*) 1 piksel.
- **Multi-Sample Enrollment (Hingga 3 Pose)**: Pendaftaran bertahap untuk satu `user_id` (`1/3: Posisi Normal`, `2/3: Agak Miring`, `3/3: Jarak Berbeda`) serta dukungan unggah massal melalui `/api/enroll/multi`.
- **Verifikasi `1:1` dan Identifikasi `1:N`**: Pencocokan terhadap `user_id` spesifik (`1:1`) atau seluruh pengguna terdaftar (`1:N`) dengan 4 mode pencocokan (`line_ncc` sebagai default, `hybrid`, `dilated_iou`, dan `orb`).
- **Cross-Device Web Vault Unlocker**: Membuat sesi Vault terkunci di laptop, menghasilkan tautan `/?session=<session_id>` untuk dibuka di ponsel (langsung mengarah ke tab **Scan** pada tampilan mobile), dan membuka kunci Vault secara *real-time* via *polling* setiap 1 detik setelah verifikasi berhasil.
- **Antarmuka Web Responsif (`BioPalm · Blueberry Yogurt`)**:
  - **Desktop (`>= 960px`)**: *Topbar* 4 tab (`Vault & Scanner`, `CV Inspector`, `Calibration & Pakem`, `Enroll & History`), *workspace* 2 kolom, *grid* inspektor CV 10 kartu, dan studio kalibrasi parameter lengkap.
  - **Mobile (`< 960px`)**: *Bottom navigation* 4 tab (`Home`, `Scan`, `Inspector`, `Settings`), *viewfinder* kamera dengan panduan 5 jari serta kontrol *Torch*/*Shutter*/*Upload*, akordeon `Advanced CV Tuning`, *wizard enroll* 3 pose, dan riwayat verifikasi lokal pada `localStorage`.

---

## Ringkasan Pipeline Computer Vision & Parameter Pakem

Seluruh parameter default (*setting* pakem) didefinisikan pada [`app/config.py`](app/config.py) dan disinkronkan langsung dengan antarmuka web:

| Tahap | Proses | Parameter / Nilai Default | Fungsi Utama |
| :--- | :--- | :--- | :--- |
| **Tahap 0** | Akuisisi & Auto-ROI | `crop_mode = "mediapipe"` | Deteksi 21 *landmarks* tangan, pelurusan *affine*, dan pemotongan ROI tengah telapak (otomatis *fallback* ke `auto_palm` jika model tidak tersedia atau tangan tidak terdeteksi). |
| **Tahap 1** | Ekstraksi Kanal Hijau | Kanal `G` (BGR index `1`) | Mengambil kanal dengan kontras pembuluh dan garis lipatan telapak paling tajam terhadap warna kulit. |
| **Tahap 2** | Normalisasi Ukuran | `256x256` (*Bilinear*) | Menyamakan resolusi seluruh ROI sebelum ekstraksi fitur agar konsisten saat dibandingkan. |
| **Tahap 3** | Peningkatan Kontras & *Smoothing* | `CLAHE Clip Limit = 1.5`, `Median 5x5` / `Bilateral`, `Black-Hat = True` | Menajamkan garis lokal, meredam tekstur pori, dan mengekstrak garis gelap saat pencahayaan ekstrem. |
| **Tahap 4** | Segmentasi Biner Adaptif | `Adaptive Block Size = 25`, `Adaptive C = 9` | Memisahkan piksel garis telapak dari latar kulit secara adaptif (*aktif saat Morphological Black-Hat dimatikan*). |
| **Tahap 5** | Morfologi & *Skeletonization* | `Min Komponen Px = 45`, *Opening/Closing* `3x3`, *Thinning* `1 px` | Membuang fragmen *noise* kecil dan menipiskan garis telapak menjadi kerangka (*skeleton*) selebar 1 piksel. |
| **Tahap 6** | Pencocokan Fitur | `matcher_mode = "line_ncc"`, `Threshold = 80%`, `Dilation = 9 px`, `Shift = ±12 px` | Menghitung kemiripan garis multi-skala & multi-rotasi (serta metrik sekunder `Dilated IoU` dan `ORB`) untuk keputusan `TERVERIFIKASI` atau `DITOLAK`. |

Penjelasan mendalam mengenai alasan pemilihan, kelebihan, serta *trade-off* tiap parameter dapat dibaca pada [METHODOLOGY.md](METHODOLOGY.md).

---

## Tech Stack

- **Bahasa & Runtime**: Python 3.12+
- **Backend API & Server**: FastAPI, Uvicorn, Python-Multipart
- **Computer Vision**: OpenCV (`opencv-python`), NumPy, MediaPipe (`HandLandmarker`)
- **Keamanan & Jaringan Lokal**: `cryptography` (pembangkitan sertifikat TLS *self-signed* otomatis untuk akses kamera LAN)
- **Frontend**: Vanilla HTML, CSS, dan JavaScript tanpa *bundler* ([`static/`](static/))
- **Pengujian**: Pytest, HTTPX

---

## Instalasi & Cara Menjalankan

### 1. Prasyarat & Instalasi Dependensi

Pastikan Python 3.12+ dan `pip` sudah terpasang, lalu instal dependensi proyek:

```bash
pip install -r requirements.txt
```

### 2. Model MediaPipe (Opsional tapi Disarankan)

Mode default `mediapipe` membutuhkan berkas model `hand_landmarker.task` di lokasi `models/hand_landmarker.task` (berkas model tidak di-commit ke repositori). Jika berkas model belum tersedia, sistem tetap berjalan dan otomatis turun ke mode `auto_palm` berbasis deteksi sela jari.

### 3. Menjalankan dengan HTTPS LAN (Disarankan untuk Akses Kamera HP)

Browser ponsel mensyaratkan koneksi **HTTPS** agar `navigator.mediaDevices.getUserMedia` dapat mengakses kamera secara langsung melalui jaringan Wi-Fi lokal. Jalankan peluncur bawaan:

```bash
python -m app.server --port 8002
```

Perintah ini otomatis mendeteksi IP LAN aktif dan membuat sertifikat TLS *self-signed* di folder `certs/` untuk `localhost`, `127.0.0.1`, dan IP LAN Anda, lalu menampilkan alamat akses:

- **Laptop**: `https://localhost:8002/`
- **Mobile**: `https://<LAN_IP>:8002/`
- **OpenAPI Docs**: `https://<LAN_IP>:8002/docs`

> **Catatan Sertifikat di Browser HP:** Saat membuka `https://<LAN_IP>:8002/` pertama kali, browser akan menampilkan peringatan *self-signed certificate*. Pilih **Advanced** lalu **Proceed** (lanjutkan) agar halaman dan izin kamera aktif.

### 4. Menjalankan Mode Pengembangan HTTP Lokal (Laptop Saja)

Jika hanya menguji di `localhost` tanpa akses webcam lintas perangkat melalui LAN IP:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Buka `http://localhost:8000/` di browser desktop.

---

## Ringkasan Endpoint API

Seluruh skema *request* dan *response* terdokumentasi otomatis melalui `/docs` (Swagger UI) dan `/redoc` (ReDoc):

| Method & Path | Ringkasan |
| :--- | :--- |
| `GET /` | Menyajikan antarmuka web responsif (`static/index.html`). |
| `GET /docs`, `GET /redoc` | Dokumentasi interaktif OpenAPI (Swagger UI dan ReDoc). |
| `GET /health` | *Health check* status layanan (`{"status": "ok", "service": "biopalm-auth"}`). |
| `GET /api/network-info` | Mengembalikan IP LAN aktif serta URL akses mobile. |
| `POST /api/pipeline/inspect` | Menjalankan dan mengembalikan pratinjau citra *pipeline* CV 6 tahap tanpa menyimpan *template*. |
| `POST /api/enroll` | Mendaftarkan 1 sampel telapak tangan untuk `user_id` (`enroll_mode`: `replace` atau `append`, maksimal 3 sampel). |
| `POST /api/enroll/multi` | Mendaftarkan 1 hingga 3 sampel telapak tangan sekaligus dalam satu permintaan. |
| `POST /api/verify` | Memverifikasi citra telapak (`1:1` jika `user_id` diisi, `1:N` jika kosong) serta membuka kunci sesi Vault jika `session_id` diberikan. |
| `GET /api/users` | Mengambil daftar seluruh pengguna terdaftar beserta jumlah sampel. |
| `GET /api/users/{user_id}/template` | Mengunduh berkas PNG *skeleton* 1-px milik pengguna (`?sample_index=0..2`). |
| `DELETE /api/users/{user_id}` | Menghapus pengguna beserta seluruh *template* yang tersimpan. |
| `POST /api/vault/session` | Membuat sesi Cross-Device Vault baru dalam status terkunci (`locked`). |
| `GET /api/vault/status/{session_id}` | Mengecek status kunci sesi Vault (`locked` atau `unlocked`). |
| `POST /api/vault/lock/{session_id}` | Mengunci kembali sesi Vault yang sedang terbuka. |

---

## Struktur Direktori

```text
BioPalm/
├── app/
│   ├── config.py               # Konstanta default dan parameter pakem CV
│   ├── main.py                 # Aplikasi FastAPI dan seluruh endpoint API
│   ├── net.py                  # Deteksi IP LAN & generator sertifikat TLS self-signed
│   ├── schemas.py              # Skema Pydantic request/response OpenAPI
│   ├── server.py               # Launcher HTTPS LAN untuk akses laptop & HP
│   ├── cv/
│   │   ├── matcher.py          # Pencocokan Line-NCC, Hybrid, Dilated IoU, dan ORB
│   │   ├── mediapipe_roi.py    # Deteksi ROI Stage-0 berbasis MediaPipe 21 landmarks
│   │   └── pipeline.py         # Implementasi pipeline OpenCV Tahap 0-5b
│   └── storage/
│       └── templates.py        # Penyimpanan multi-sampel user & state sesi Vault
├── static/
│   ├── assets/                 # Aset ikon & panduan SVG antarmuka
│   ├── app.js                  # Logika UI responsif, kamera burst, slider, Vault, dan API
│   ├── index.html              # Markup UI Desktop & Mobile
│   └── styles.css              # Desain sistem BioPalm · Blueberry Yogurt
├── tests/
│   ├── test_api.py             # Pengujian integrasi endpoint FastAPI & Vault
│   └── test_pipeline.py        # Pengujian unit pipeline CV & algoritma pencocokan
├── certs/                      # Sertifikat TLS lokal (dibuat otomatis oleh app.server)
├── data/                       # Penyimpanan template pengguna lokal (users.json & PNG)
├── models/                     # Model MediaPipe hand_landmarker.task (lokal)
├── METHODOLOGY.md              # Dokumentasi metodologi & trade-off parameter pakem
├── pyproject.toml              # Konfigurasi Pytest
└── requirements.txt            # Daftar dependensi Python
```

---

## Pengujian

Jalankan seluruh rangkaian pengujian unit dan integrasi (*pipeline* OpenCV, MediaPipe *fallback*, API FastAPI, dan alur *Cross-Device Vault*) menggunakan:

```bash
pytest -v
```

Seluruh 16 *test case* pada [`tests/test_api.py`](tests/test_api.py) dan [`tests/test_pipeline.py`](tests/test_pipeline.py) berjalan secara otomatis tanpa membutuhkan kamera fisik.
