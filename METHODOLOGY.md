# Metodologi Konfigurasi Parameter BioPalm

Dokumen ini menjelaskan metodologi di balik pengaturan (*setting*) default pada antarmuka **BioPalm Auth** beserta alasan pemakaian, kelebihan, dan *trade-off* setiap pilihan. Penjelasan disusun berurutan mengikuti alur pemrosesan sistem dari pengambilan area telapak tangan hingga keputusan verifikasi.

> **Catatan Kontekstual Implementasi:** Seluruh nilai dan perilaku parameter dalam dokumen ini mengacu langsung pada konfigurasi aktual sistem pada [`app/config.py`](app/config.py), [`app/cv/pipeline.py`](app/cv/pipeline.py), [`app/cv/mediapipe_roi.py`](app/cv/mediapipe_roi.py), [`app/cv/matcher.py`](app/cv/matcher.py), [`app/main.py`](app/main.py), dan [`static/app.js`](static/app.js).

---

## Ringkasan Pengaturan yang Dibahas

| Kelompok | Parameter / Kontrol | Nilai Aktif | Peran Utama |
| :--- | :--- | :--- | :--- |
| Akuisisi & ROI (Tahap 0) | Crop Mode | `mediapipe` (21 Landmarks) | Deteksi area telapak & pelurusan orientasi |
| Peningkatan Citra (Tahap 3) | CLAHE Clip Limit | `1.5` | Peningkatan kontras lokal garis telapak |
| Peningkatan Citra (Tahap 3) | Morphological Black-Hat | Aktif (`checked`) | Ekstraksi garis gelap di kondisi cahaya ekstrem |
| Segmentasi (Tahap 4) | Adaptive Block Size | `25` | Ukuran area lokal (*aktif jika Black-Hat mati*) |
| Segmentasi (Tahap 4) | Adaptive C (Sensitivitas) | `9` | Pengatur kepekaan ambang batas garis |
| Pembersihan Noise (Tahap 5) | Min Komponen Px | `45` | Pembuangan fragmen *noise* kecil pada *skeleton* |
| Pencocokan (Tahap 6) | Matcher Mode | `line_ncc` | Metode pencocokan garis multi-skala & rotasi |
| Pencocokan (Tahap 6) | Threshold Skor | `80%` (`0.80`) | Batas minimal kemiripan untuk verifikasi |
| Pencocokan (Tahap 6) | Dilation Tolerance | `9` px | Lebar pita toleransi metrik sekunder IoU |
| Pencocokan (Tahap 6) | Shift Alignment | `±12` px | Batas pencarian geser metrik sekunder IoU |
| Kontrol Pengujian & Sesi | User ID, Display Name, Vault Session ID, Snapshot | Opsional / Nonaktif | Identitas 1:1 vs 1:N, Vault, dan penguncian frame uji |

---

## 1. Tahap 0 — Deteksi & Penyelarasan Area Telapak (ROI)

### Crop Mode: `mediapipe` (21 Landmarks AI + OpenCV 1–6)

**Apa yang dilakukan:** Sistem mendeteksi 21 titik sendi tangan (*landmarks*) menggunakan model AI **MediaPipe Hand Landmarker**, meluruskan posisi tangan secara otomatis berdasarkan sumbu pangkal jari telunjuk hingga kelingking serta pergelangan tangan, lalu memotong bagian tengah telapak tangan sebagai *Region of Interest* (ROI). Jika deteksi MediaPipe gagal, sistem otomatis turun (*fallback*) ke deteksi sela jari berbasis warna kulit (`auto_palm`).

- **Alasan pemakaian:** Posisi telapak tangan pengguna di depan kamera jarang benar-benar tegak lurus atau berada tepat di tengah bingkai. Dengan 21 titik anatomis tangan, sistem dapat mengenali arah tangan kiri maupun kanan, meluruskan kemiringannya, serta membentuk masker area dalam telapak agar latar belakang dan tepi jari tidak ikut terbaca sebagai garis.
- **Kelebihan:**
  - Jauh lebih tahan terhadap latar belakang yang mirip warna kulit dibandingkan deteksi berbasis warna semata.
  - Mampu menormalkan orientasi tangan kiri/kanan dan rotasi tangan sebelum masuk ke tahap OpenCV (Tahap 1–6).
  - Memberikan kotak ROI yang konsisten pada bagian tengah telapak tangan meskipun jarak tangan sedikit berubah.
- **Trade-off:**
  - Membutuhkan beban komputasi dan waktu muat model AI (`hand_landmarker.task`) lebih tinggi dibandingkan pemotongan statis seperti `center_square`.
  - Jika tangan terlalu dekat, terpotong di tepi kamera, atau cahaya sangat minim hingga *landmark* tidak terdeteksi (ambang kepercayaan `0.45`), sistem harus beralih ke mode cadangan (`auto_palm`).

**Perbandingan singkat dengan mode lain di dropdown:**
- `auto_palm` (Deteksi Sela Jari + Rotasi): Lebih ringan tanpa model AI, tetapi bergantung pada segmentasi warna kulit YCrCb + HSV sehingga lebih rentan salah potong jika warna latar belakang menyerupai kulit.
- `center_square` (75% tengah): Paling cepat dan deterministik, namun menuntut pengguna menaruh telapak tepat di tengah kotak panduan tanpa miring.
- `full` (gambar sudah ROI): Dipakai khusus untuk dataset uji yang gambarnya memang sudah berupa potongan ROI telapak tangan.

---

## 2. Tahap 3 — Peningkatan Kontras & Penekanan Garis

### CLAHE Clip Limit: `1.5`

**Apa yang dilakukan:** CLAHE (*Contrast Limited Adaptive Histogram Equalization*) meningkatkan kontras secara lokal per petak gambar (`8×8`), sedangkan nilai *Clip Limit* `1.5` membatasi seberapa agresif kontras diperkuat di setiap petak.

- **Alasan pemakaian:** Garis utama telapak tangan sering tampak samar akibat pantulan cahaya atau kamera webcam yang kurang tajam. Nilai `1.5` dipilih sebagai titik moderat untuk memperjelas lekukan garis tanpa memperbesar *noise* tekstur pori kulit secara berlebihan.
- **Kelebihan:**
  - Memperjelas garis telapak pada area yang agak gelap maupun terang secara merata.
  - Angka `1.5` cukup konservatif sehingga bintik halus dan pori-pori kulit tidak ikut mengeras menjadi garis palsu.
- **Trade-off:**
  - Jika diturunkan terlalu rendah (mendekati `1.0`), garis halus telapak pada kamera berkualitas rendah berisiko hilang saat tahap binarisasi.
  - Jika dinaikkan terlalu tinggi (misalnya `3.0–4.0`), *noise* sensor kamera dan kerutan mikro kulit ikut menonjol sehingga memperbesar peluang *false detail* di hasil akhir.

### Morphological Black-Hat: Aktif (`checked`)

**Apa yang dilakukan:** Operasi morfologi *Black-Hat* (dengan elemen elips `15×15`) menyaring citra agar hanya bagian lekukan gelap berukuran sempit (seperti garis telapak tangan) yang ditonjolkan, sementara variasi terang-gelap permukaan kulit yang luas diredam.

- **Alasan pemakaian:** Pada penggunaan nyata (lampu ruangan, cahaya jendela dari samping, atau bayangan jari), permukaan telapak tangan sering memiliki pencahayaan tidak merata. Black-Hat efektif memisahkan garis telapak dari gradien bayangan tersebut.
- **Kelebihan:**
  - Sangat tangguh terhadap pencahayaan ekstrem, silau sebagian, maupun bayangan melintang di telapak tangan.
  - Menghasilkan peta garis yang jauh lebih bersih dengan latar belakang kulit yang seragam sebelum proses *thresholding*.
- **Trade-off:**
  - **Perilaku aktual kode:** Ketika Black-Hat aktif, Tahap 4 beralih dari *Adaptive Gaussian Thresholding* ke **Otsu Thresholding + batas lantai minimum** (`BLACKHAT_MIN_FLOOR = 12`). Akibatnya, slider `Adaptive Block Size` tidak dipakai selama Black-Hat dicentang.
  - Dapat melemahkan garis yang sangat lebar atau dangkal jika ukurannya melebihi jendela kernel `15×15`, dan sedikit menambah waktu pemrosesan morfologi.

---

## 3. Tahap 4 & 5 — Segmentasi Garis & Pembersihan Noise

### Adaptive Block Size: `25`

**Apa yang dilakukan:** Menentukan ukuran area tetangga (`25×25` piksel) yang dipakai untuk menghitung ambang batas lokal ketika metode *Adaptive Gaussian Thresholding* dijalankan.

- **Alasan pemakaian:** Pada citra ROI berukuran `256×256` piksel, jendela `25×25` (sekitar `10%` lebar gambar) cukup lebar untuk mencakup garis telapak sekaligus kulit di sekitarnya sebagai pembanding lokal.
- **Kelebihan:**
  - Saat mode non-Black-Hat digunakan, ukuran `25` mampu beradaptasi dengan perubahan terang-gelap lokal tanpa memecah garis utama menjadi garis putus-putus.
- **Trade-off:**
  - **Catatan penting:** Pada konfigurasi di gambar (Black-Hat **aktif**), parameter `Adaptive Block Size = 25` **tidak berpengaruh** karena Tahap 4 menggunakan *Otsu Thresholding*. Nilai ini baru aktif apabila centang *Morphological Black-Hat* dimatikan.
  - Jika aktif dan nilainya terlalu kecil, bagian tengah garis tebal bisa berlubang; jika terlalu besar, adaptivitas terhadap bayangan lokal berkurang.

### Adaptive C (Sensitivitas): `9`

**Apa yang dilakukan:** Mengatur seberapa sensitif sistem dalam memutuskan suatu piksel dianggap sebagai garis telapak atau latar kulit.

- **Alasan pemakaian:** Nilai `9` adalah titik tengah kalibrasi default (`ADAPTIVE_C = 9`). Pada mode Black-Hat aktif, selisih nilai slider ini terhadap `9` menggeser batas minimum deteksi garis (`BLACKHAT_MIN_FLOOR = 12`), sedangkan pada mode Adaptive Gaussian nilai `9` mengurangi rata-rata lokal agar *noise* halus tidak ikut menjadi putih.
- **Kelebihan:**
  - Memberikan keseimbangan antara kelengkapan garis utama telapak dan kebersihan latar belakang dari bintik acak.
- **Trade-off:**
  - Nilai lebih kecil (`< 9`) membuat deteksi lebih peka—membantu jika garis telapak sangat tipis, tetapi berisiko meloloskan lebih banyak *noise*.
  - Nilai lebih besar (`> 9`) membuat penyaringan lebih ketat—garis menjadi sangat bersih, tetapi garis telapak yang pudar bisa terputus atau hilang.

### Min Komponen Px (Hapus Noise): `45`

**Apa yang dilakukan:** Setelah garis ditipiskan menjadi kerangka setebal 1 piksel (*Zhang-Suen skeletonization*), sistem menghitung ukuran setiap potongan garis yang terhubung. Potongan yang panjang/luasnya kurang dari `45` piksel otomatis dihapus.

- **Alasan pemakaian:** Pori-pori kulit, rambut halus, atau *noise* sensor kamera sering berubah menjadi titik atau garis pendek terisolasi setelah proses penipisan. Garis biometrik telapak tangan yang stabil biasanya membentuk struktur panjang yang saling terhubung.
- **Kelebihan:**
  - Membersihkan hasil *skeleton* secara signifikan tanpa merusak garis utama telapak tangan.
  - Mengurangi peluang kecocokan palsu akibat *noise* acak saat proses pencocokan.
- **Trade-off:**
  - Jika disetel terlalu tinggi (misalnya `80–100`), garis telapak asli yang kebetulan terputus menjadi segmen-segmen pendek ikut terhapus.
  - Jika disetel terlalu rendah (`0–15`), banyak serpihan *noise* tertinggal dan dapat mengaburkan pola garis utama.

---

## 4. Tahap 6 — Pencocokan Fitur & Keputusan Verifikasi

### Matcher Mode: `line_ncc` (Soft Line Alignment Multi-Skala / Rotasi)

**Apa yang dilakukan:** Sebelum dibandingkan, gambar *skeleton* 1 piksel milik sampel uji dan *template* dilembutkan (*Gaussian blur* `21×21`) menjadi peta garis lunak (*soft line-map*). Sistem lalu mencari kemiripan korelasi tertinggi (`Normalized Cross-Correlation`) sambil menguji beberapa variasi kecil skala (`0.85` hingga `1.18`) dan sudut rotasi (`-8°` hingga `+8°`) serta pergeseran posisi.

- **Alasan pemakaian:** Pada pemindaian kamera nyata, jarak tangan dan kemiringan kecil antar-pengambilan sampel hampir selalu sedikit berbeda. Pencocokan piksel-ke-piksel secara kaku mudah gagal hanya karena garis bergeser beberapa piksel atau skala tangan berubah sedikit.
- **Kelebihan:**
  - Tahan terhadap perbedaan jarak (skala kecil), kemiringan sisa (`±8°`), dan pergeseran posisi setelah Tahap 0.
  - Menilai kemiripan struktur garis secara menyeluruh, bukan hanya sekadar tumpang tindih biner yang kaku.
- **Trade-off:**
  - Lebih berat secara komputasi dibandingkan `dilated_iou` karena mengevaluasi 25 kombinasi skala dan rotasi (`5` skala × `5` sudut) per perbandingan sampel.
  - Efek pelembutan garis membuat struktur garis yang sangat berdekatan agak menyatu jika *blur* terlalu lebar, sehingga ketajaman penolakan terhadap tangan berbeda harus dijaga lewat `Threshold Skor`.

**Perbandingan singkat dengan mode lain di dropdown:**
- `hybrid` (70% Line NCC + 30% ORB): Menggabungkan pola garis (`line_ncc`) dengan titik unik tekstur kulit (`ORB`); cocok saat kualitas gambar tajam, tetapi skor ORB bisa turun pada gambar buram/halus.
- `dilated_iou` (Skeleton Toleran): Paling cepat dan sederhana karena hanya menebalkan garis lalu menghitung irisan area (*Intersection over Union*), namun tidak mengompensasi variasi skala maupun rotasi sisa.
- `orb` (Keypoint ORB CLAHE): Berfokus pada titik fitur lokal (*keypoint*) dari citra abu-abu CLAHE, tidak memakai *skeleton* garis; rentan gagal jika gambar terlalu halus atau pencahayaan berubah drastis.

### Threshold Skor: `80%` (`0.80`)

**Apa yang dilakukan:** Ambang batas keputusan autentikasi. Pengguna dinyatakan terverifikasi (`MATCHED`) hanya jika skor kecocokan tertinggi terhadap *template* mencapai minimal `0.80` (`80%`).

- **Alasan pemakaian:** Pada metode `line_ncc`, korelasi peta garis lunak secara alami menghasilkan nilai yang relatif tinggi ketika garis utama sejajar. Angka `80%` dipakai untuk menjaga keamanan agar telapak tangan orang lain (*impostor*) tertolak tanpa membuat pemilik asli terlalu sering ditolak (*false reject*).
- **Kelebihan:**
  - Memberikan pemisahan yang seimbang antara kenyamanan pengguna (*usability*) dan keamanan autentikasi.
- **Trade-off:**
  - Menaikkan threshold (misalnya `85%–90%`) memperketat keamanan (menekan *False Acceptance Rate / FAR*), tetapi meningkatkan risiko pengguna asli gagal login (*False Rejection Rate / FRR*) saat posisi tangan atau pencahayaan sedikit berubah.
  - Menurunkan threshold (misalnya `65%–75%`) memudahkan login dalam kondisi sulit, tetapi memperbesar risiko tangan orang lain dengan pola garis mirip lolos verifikasi.

### Dilation Tolerance: `9` px & Shift Alignment: `±12` px

**Apa yang dilakukan:**
- **Dilation Tolerance (`9` px):** Menebalkan garis *skeleton* 1 piksel menggunakan kernel elips `9×9` agar garis memiliki lebar toleransi sekitar `±4` piksel di kedua sisi.
- **Shift Alignment (`±12` px):** Menggeser citra dalam rentang `-12` hingga `+12` piksel secara horizontal dan vertikal (pencarian kasar per `3` px lalu halus per `1` px) untuk mencari posisi tumpang tindih terbaik.

- **Alasan pemakaian:** Disediakan untuk memberi toleransi pergeseran spasial saat membandingkan dua garis *skeleton* tipis yang sangat rentan terhadap selisih beberapa piksel.
- **Kelebihan:**
  - Pada mode `dilated_iou`, kombinasi keduanya mencegah skor jatuh mendekati nol akibat geseran kecil antara saat pendaftaran (*enroll*) dan verifikasi (*verify*).
- **Trade-off:**
  - **Perilaku aktual kode:** Saat `Matcher Mode` disetel ke `line_ncc` (seperti pada pengaturan di gambar), kedua slider ini **hanya digunakan untuk menghitung metrik diagnostik sekunder (`dilated_iou`)** dan **tidak memengaruhi skor utama maupun keputusan `verified`**. Keduanya baru menjadi penentu skor utama jika `Matcher Mode` diganti ke `dilated_iou`.
  - Jika aktif sebagai penentu skor (`dilated_iou`), nilai toleransi dilasi atau geser yang terlalu besar dapat melonggarkan pencocokan hingga menurunkan ketelitian.

---

## 5. Kontrol Operasional & Pengujian pada Antarmuka

Selain parameter Computer Vision di atas, panel pada gambar juga memiliki empat kontrol alur kerja:

1. **User ID (untuk Enroll / Verify 1:1):**
   - **Fungsi & Alasan:** Jika diisi saat verifikasi, sistem hanya membandingkan telapak uji dengan milik satu pengguna tersebut (**verifikasi 1:1**). Jika dikosongkan saat verifikasi, sistem membandingkan dengan semua pengguna terdaftar (**identifikasi 1:N**).
   - **Kelebihan & Trade-off:** Mode `1:1` jauh lebih cepat dan berisiko salah identifikasi lebih kecil dibanding `1:N`, tetapi mengharuskan pengguna mengetik ID terlebih dahulu.
2. **Display Name (Enroll):**
   - **Fungsi & Alasan:** Label nama yang ramah pembaca untuk ditampilkan di daftar pengguna dan dashboard akses saat pendaftaran (`Enroll`), terpisah dari `User ID` yang bersifat alfanumerik.
3. **Vault Session ID (opsional):**
   - **Fungsi & Alasan:** Menghubungkan proses verifikasi telapak tangan dengan sesi *Cross-Device Web Unlocker (Vault)*. Ketika verifikasi sukses dan `session_id` valid diisi, sesi Vault otomatis terbuka (*unlocked*).
4. **Pakai Snapshot Terakhir (uji ulang slider):**
   - **Fungsi & Alasan:** Nonaktif secara default (`unchecked`) agar sistem selalu mengambil frame terbaru dari webcam atau unggahan baru. Jika dicentang setelah menekan *Bekukan Snapshot*, sistem membekukan satu gambar yang sama sehingga peneliti dapat menggeser-geser parameter (seperti `CLAHE`, `Adaptive C`, atau `Threshold`) dan melihat efek murni parameternya tanpa bias gerakan tangan baru.

---

## 6. Tabel Ringkasan Trade-off Parameter Utama

| Parameter | Nilai Default | Efek Jika Nilai Dinaikkan / Diaktifkan | Efek Jika Nilai Diturunkan / Dimatikan | Kondisi Aktif di Settingan Saat Ini |
| :--- | :--- | :--- | :--- | :--- |
| **Crop Mode** | `mediapipe` | Lebih stabil di latar kompleks, tetapi butuh beban AI | Mode lain (`auto_palm` / `center_square`) lebih ringan, tetapi rentan latar mirip kulit / salah posisi | **Aktif sebagai pengambil ROI utama** |
| **CLAHE Clip Limit** | `1.5` | Garis samar makin jelas, tetapi *noise* pori ikut menguat | Gambar lebih halus bebas *noise*, tetapi garis tipis bisa pudar | **Aktif penuh (Tahap 3)** |
| **Morphological Black-Hat** | Aktif (`True`) | Tahan cahaya ekstrem & bayangan, tetapi mengabaikan `Adaptive Block Size` | Mengaktifkan `Adaptive Gaussian`, lebih sederhana tetapi lebih sensitif bayangan | **Aktif penuh (Tahap 3 & 4)** |
| **Adaptive Block Size** | `25` | Area pembanding lokal lebih luas, kurang sensitif bayangan sempit | Adaptasi bayangan sempit lebih baik, tetapi garis tebal rawan berlubang | **Tidak dominan** (terlewati selama Black-Hat aktif) |
| **Adaptive C** | `9` | Penyaringan makin ketat (bersih, tetapi garis pudar rawan putus) | Deteksi makin peka (garis lengkap, tetapi *noise* mudah lolos) | **Aktif sebagai offset floor** |
| **Min Komponen Px** | `45` | Sisa bintik *noise* bersih total, tetapi segmen garis terputus bisa hilang | Fragmen garis pendek tetap utuh, tetapi banyak titik *noise* tertinggal | **Aktif penuh (Tahap 5)** |
| **Matcher Mode** | `line_ncc` | Tahan variasi skala & sudut kecil, tetapi komputasi lebih berat | Mode `dilated_iou` lebih cepat, tetapi tidak tahan rotasi/skala | **Aktif sebagai skor utama (Tahap 6)** |
| **Threshold Skor** | `80%` | Keamanan lebih tinggi (*FAR* turun), tetapi pengguna asli lebih sering ditolak (*FRR* naik) | Login lebih mudah, tetapi risiko salah terima (*false accept*) meningkat | **Aktif sebagai batas verifikasi** |
| **Dilation Tolerance** | `9` px | Lebih toleran geseran tipis, tetapi ketajaman jarak antargaris menurun | Pencocokan lebih ketat, tetapi geseran kecil mudah gagal | **Hanya metrik sekunder** (pada `line_ncc`) |
| **Shift Alignment** | `±12` px | Toleran posisi telapak agak bergeser, tetapi proses pencarian lebih lama | Lebih cepat, tetapi posisi tangan harus lebih presisi | **Hanya metrik sekunder** (pada `line_ncc`) |
