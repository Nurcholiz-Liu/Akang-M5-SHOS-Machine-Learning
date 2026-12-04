# Milestone 4 — Pengembangan SHOS dan Komparasi Model

Ini **kelanjutan Milestone 1**, bukan penelitian baru. Dataset, target regresi dan pembagian waktu tetap M5 Walmart; model LightGBM/CatBoost lama dipertahankan dan **Random Forest** ditambahkan sebagai pembanding.

## Yang sudah tersedia di GitHub
- [EDA dari data mentah](notebooks/00_EDA_Dari_Data_Mentah.ipynb)
- [EDA mendalam](notebooks/01_UAS_EDA_Analisis_Mendalam.ipynb)
- [Notebook 12 tahap pemodelan dari RUN KONTROL AI](notebooks/02_Model_RunAll_KONTROL_AI.ipynb) (13/13 sel kode terisi output)
- [Rolling-origin dan sensitivitas SHOS](notebooks/03_Rolling_Origin_dan_Sensitivitas.ipynb)
- [Kode Python](kode/), [konfigurasi](konfigurasi/), [metrik](hasil/), [referensi](referensi/), [panduan input EDA](EDA/) dan [requirements.txt](requirements.txt).

## Laporan Word dan PDF
Dokumen utama paling baru adalah **81 halaman**, dengan nama:
- `Laporan_Milestone4_Akang_Audit_Terbaru.docx`
- `Laporan_Milestone4_Akang_Audit_Terbaru.pdf`

**Kedua berkas ada di ZIP unduhan, namun belum berhasil dikirim sebagai biner ke GitHub.** Saat baru dilengkapi unggah manual di [folder laporan](laporan/), barulah tandai sebagai siap dikumpulkan.

## Dua eksekusi yang tidak boleh dicampur
- **Colab mahasiswa (bukti tangkapan layar):** Random Forest B1 MAE validasi 2,0277; test 2,2311; F1 test 0,8521. File CSV prediksi per baris dari run yang sama **belum didapatkan**.
- **Run kontrol AI (13/13 sel sukses):** B1 MAE validasi 2,026781; test 2,232495; F1 test 0,852512; 655.200 baris prediksi tersedia di paket lengkap.

Keduanya bukan eksperimen dengan output identik. Hasil diagnostik rolling-origin dan sensitivitas juga merupakan eksperimen tambahan terpisah. Jangan menyalin R², galat per kelompok, atau bootstrap dari run kontrol sebagai hasil Colab terbaru.

**Kesimpulan sementara:** SHOS membantu MAE sekitar 0,76–0,88%, namun peningkatan kecil dan RMSE memburuk dalam 4/9 perbandingan rolling-origin. Belum dapat diklaim unggul pada semua metrik.

## Berkas pengumpulan yang diwajibkan
PDF laporan, notebook/source dengan output, metode/representasi fitur, tabel hasil komparatif, grafik/bukti eksperimen, pembahasan keterbatasan dan model yang diusulkan ke tahap berikutnya. Word disertakan dalam ZIP karena pengguna memintanya. Jangan unggah jurnal berhak cipta tanpa izin.

## Agar seluruh eksperimen bisa diulang
Input `HASIL_EDA_M5_SHOS.zip` tersedia dalam ZIP lengkap di folder Milestone4/data, **belum ditambahkan ke GitHub karena ukuran**. Mahasiswa perlu menjalankan sendiri notebook dan mengekspor `prediksi_seluruh_varian.csv.gz` dari eksekusi Colab terbaru, serta notebook .ipynb dengan outputnya.
