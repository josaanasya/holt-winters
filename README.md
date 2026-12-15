---
title: Peramalan Holt-Winters
emoji: 📈
colorFrom: pink
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Aplikasi Peramalan Deret Waktu Bulanan — Metode Holt-Winters

Aplikasi web interaktif berbasis **Python** dan **Streamlit** untuk melakukan peramalan deret waktu bulanan menggunakan metode **Holt-Winters (*Triple Exponential Smoothing*)** model **Aditif** dan **Multiplikatif**.

Seluruh rumus inisialisasi, pemulusan ($A_t, T_t, S_t, F_t$), ukuran kesalahan ($\text{MSE}, \text{RMSE}, \text{MAE}, \text{MAPE}$), grid search tervektorisasi, serta ekspor Excel berumus hidup ditulis eksplisit dengan Python dan NumPy tanpa `statsmodels` sebagai inti perhitungan agar setiap langkah dapat diperiksa dan cocok dengan perhitungan Excel.

---

## Fitur Utama (7 Halaman Minimalis & Responsif)

1. **Dashboard:** Ringkasan 4 kartu KPI (nilai terakhir, ramalan bulan depan, model terpilih, akurasi prediksi), grafik Tren & Prediksi, kartu Ringkasan tahunan, dan Catatan Sistem otomatis.
2. **Data:** Tabel interaktif ramah mobile (`data_editor`) untuk edit/tambah/hapus baris langsung, `+ Tambah Data`, `Impor Excel/CSV` (termasuk tempel data manual), `Pakai Data Contoh`, serta validasi data bulanan.
3. **Prediksi:** Panel parameter (Aditif/Multiplikatif, slider $\alpha, \beta, \gamma$, $L$, latih/uji, tombol Proses Prediksi & Grid Search), grafik perbandingan + ramalan ke depan, kartu Akurasi Metode, dan tabel ramalan 6–24 bulan.
4. **Perhitungan:** Rumus LaTeX, chip nilai awal ($A_L, T_L, S_i$), slider **Contoh Hitungan Satu Baris**, serta tabel pemulusan berwarna persis susunan Excel.
5. **Evaluasi:** Tabel perbandingan Aditif vs Multiplikatif vs Naif Musiman, Top 10 Grid Search dengan peringatan *overfitting*, dan grafik batang residual data uji.
6. **Riwayat:** Track record otomatis (SQLite lokal) setiap prediksi, pencarian parameter, dan dataset yang pernah digunakan, lengkap dengan tombol **Muat Ulang**, pencarian, dan ekspor CSV.
7. **Unduh:** Ekspor **Excel berumus hidup (`.xlsx`)**, CSV tabel perhitungan, dan CSV ramalan ke depan beserta ringkasan 12 bulan ke depan.

---

## Struktur Proyek

```text
holt-winters-forecasting/
├── api/
│   ├── __init__.py
│   └── index.py              # Vercel Python Serverless API (/api/*)
├── public/
│   ├── index.html            # Antarmuka web statis cepat untuk Vercel & HP
│   ├── styles.css            # Tema minimalis pink responsif + animasi hover
│   └── app.js                # Logika UI, Plotly.js, KaTeX, Riwayat localStorage
├── core/
│   ├── __init__.py
│   ├── holtwinters.py        # Rumus murni Holt-Winters, grid search NumPy, metrik
│   ├── excel_export.py       # Pembuat file Excel berumus hidup (kolom A-O, Q-R)
│   └── history_store.py      # Penyimpanan track record lokal (SQLite untuk Streamlit)
├── data/
│   └── gorontalo_berangkat.csv
├── pages/                    # Versi Streamlit opsional untuk lokal / Streamlit Cloud
├── tests/
│   ├── test_holtwinters.py   # Uji emas & verifikasi rumus Excel
│   ├── test_history_store.py # Uji CRUD SQLite riwayat analisis
│   ├── test_vercel_api.py    # Uji endpoint serverless Vercel & upload Excel/CSV
│   └── test_app_pages.py     # Uji seluruh 7 halaman Streamlit
├── vercel.json               # Konfigurasi routing & bundle Python Vercel
├── app.py                    # Titik masuk versi Streamlit (opsional)
├── requirements.txt          # Dependensi ringkas untuk Vercel (numpy, pandas, openpyxl)
├── requirements-streamlit.txt# Dependensi tambahan bila menjalankan versi Streamlit
├── requirements-dev.txt      # Dependensi pengujian pytest
├── Dockerfile                # Cadangan Docker (Hugging Face Spaces / Render)
├── render.yaml               # Konfigurasi cadangan Render
├── pytest.ini
├── .gitignore
└── README.md
```

---

## 1. Menjalankan di Komputer Lokal

Pastikan **Python 3.11** sudah terpasang di komputer Anda.

```bash
# 1. Masuk ke folder proyek
cd holt-winters-forecasting

# 2. (Disarankan) Buat dan aktifkan virtual environment
python -m venv .venv
# Di Windows PowerShell:
.venv\Scripts\Activate.ps1
# Di macOS / Linux:
# source .venv/bin/activate

# 3. Pasang seluruh library yang dibutuhkan
pip install -r requirements.txt

# 4. Jalankan aplikasi Streamlit
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada alamat `http://localhost:8501`.

### Menjalankan Pengujian Otomatis (`pytest`)

```bash
pip install -r requirements-dev.txt
pytest -v
```

---

## 2. Cara Upload Proyek ke GitHub dari Nol

Jika Anda baru pertama kali menggunakan GitHub:

1. Buat akun gratis di [github.com](https://github.com) lalu klik tombol **New repository** (`+` di pojok kanan atas).
2. Beri nama repositori, misalnya `holt-winters-gorontalo`, pilih **Public**, lalu klik **Create repository** (biarkan kosong tanpa menambah README baru).
3. Pastikan **Git** sudah terpasang di komputer Anda, lalu buka terminal/PowerShell di dalam folder `holt-winters-forecasting` dan jalankan perintah berikut satu per satu:

```bash
git init
git add .
git commit -m "Proyek awal aplikasi peramalan Holt-Winters"
git branch -M main
git remote add origin https://github.com/USERNAME_ANDA/holt-winters-gorontalo.git
git push -u origin main
```

*(Ganti `USERNAME_ANDA` dengan nama pengguna GitHub Anda. Jika diminta login, ikuti jendela login browser yang muncul.)*

---

## 3. Cara Deploy Gratis di Vercel (Utama)

Proyek ini sudah dilengkapi frontend statis di folder `public/` dan API Python serverless di `api/index.py` + `vercel.json` (dengan `requirements.txt` ringan agar muat di batas 250 MB Vercel):

1. Pastikan seluruh file terbaru (termasuk folder `public/`, `api/`, `vercel.json`, dan `requirements.txt`) sudah di-push ke repositori GitHub Anda.
2. Buka [vercel.com](https://vercel.com) → login dengan akun **GitHub** Anda.
3. Klik **Add New... → Project**, lalu **Import** repositori GitHub Anda.
4. Pada pengaturan proyek:
   - **Framework Preset:** biarkan **Other**.
   - **Build Command:** kosongkan (default).
   - **Output Directory:** biarkan kosong (`public/` otomatis dilayani oleh Vercel).
5. Klik **Deploy** dan tunggu 30–90 detik sampai status menjadi **Ready**.
6. Buka link `https://nama-proyek.vercel.app` di laptop atau HP!

### Pilihan Cadangan Lainnya

#### Opsi B — Streamlit Community Cloud (Versi `app.py`)

1. Buka [share.streamlit.io](https://share.streamlit.io) lalu masuk menggunakan akun **GitHub** Anda.
2. Klik tombol **Create app** (atau **New app**).
3. Pilih repositori GitHub `holt-winters-gorontalo`, branch `main`, dan file utama **`app.py`**.
4. Klik **Deploy!** dan tunggu 1–3 menit sampai aplikasi aktif.
5. Anda akan mendapatkan URL publik gratis seperti `https://nama-aplikasi.streamlit.app`.

---

### Opsi B — Hugging Face Spaces (Cadangan, SDK Docker Port 7860)

Proyek ini sudah menyertakan `Dockerfile` dan konfigurasi header YAML (`sdk: docker`, `app_port: 7860`) di bagian paling atas `README.md`.

1. Buat akun gratis di [huggingface.co](https://huggingface.co).
2. Klik **New Space** pada menu profil Anda.
3. Isi nama Space (misalnya `holt-winters-gorontalo`), pilih **Space SDK: Docker** (pilihan *Blank*), dan pilih hardware gratis (**CPU basic - Free**).
4. Klik **Create Space**.
5. Unggah semua file proyek ke Space tersebut (bisa lewat menu **Files → Add file → Upload files** di web, atau lewat `git push` ke URL remote Space Anda).
6. Hugging Face akan otomatis membangun image dari `Dockerfile` dan menjalankan Streamlit pada port `7860`.

---

### Opsi C — Render (Free Web Service dengan Docker)

Proyek ini juga sudah dilengkapi `Dockerfile` yang membaca variabel lingkungan `$PORT` serta `render.yaml`.

1. Buat akun gratis di [render.com](https://render.com) dan hubungkan dengan akun **GitHub** Anda.
2. Klik **New + → Web Service**, lalu pilih repositori GitHub `holt-winters-gorontalo`.
3. Pada bagian **Runtime / Language**, pilih **Docker** (atau gunakan *Blueprint* untuk membaca `render.yaml` secara otomatis).
4. Pilih paket **Free**, biarkan *Health Check Path* ke `/_stcore/health`, lalu klik **Create Web Service**.
5. Render akan membangun container Docker dan menjalankan aplikasi sesuai variabel `$PORT` secara otomatis.

---

## Sumber Data Contoh

- **Data contoh bawaan:** Jumlah penumpang berangkat di bandara Provinsi Gorontalo (Januari 2015 – Desember 2019), BPS / Portal Data Indonesia.
- Pengguna dapat langsung menginput atau mengimpor data sendiri melalui menu **Data**, serta melihat kembali jejak analisis melalui menu **Riwayat**.
