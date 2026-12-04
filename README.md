# Kelompok Akang — Pembelajaran Mesin M5 Walmart

Proyek berkelanjutan tentang **prediksi jumlah unit penjualan mingguan produk intermiten** menggunakan dataset **M5 Walmart**. Dataset dan masalah prediksi **tidak diganti** untuk mendapatkan nilai model yang lebih bagus.

## Navigasi sederhana untuk dosen

| Tahap | EDA | Laporan | Code .ipynb |
|---|---|---|---|
| Milestone 1 | [EDA](Milestone1/EDA/) | [Laporan](Milestone1/laporan/) | [Code](Milestone1/Code/) |
| Milestone 4 | [EDA](Milestone4/EDA/) | [Laporan](Milestone4/laporan/) | [Code](Milestone4/Code/) |

**Status berkas laporan:** Word/PDF versi terbaru tersimpan dalam ZIP paket lengkap, tetapi **belum semuanya diunggah ke folder laporan GitHub**. Notebook *Run All* pada Milestone4/Code adalah run kontrol AI, bukan notebook hasil Colab mahasiswa yang terakhir. Berkas lama tidak dihapus untuk menjaga riwayat audit.

## Dua milestone utama

| Tahap | Folder GitHub | Isi |
|---|---|---|
| **Milestone 1 (UTS)** | [Milestone1](Milestone1/) | Notebook EDA UTS, LightGBM dan CatBoost awal; laporan UTS ada pada paket ZIP |
| **Milestone 4** | [Milestone4](Milestone4/) | EDA M5, fitur SHOS, LightGBM/CatBoost/Random Forest, kode, konfigurasi, tabel komparatif, audit dan referensi |

**Berkas proyek final yang diunduh dari ChatGPT** disusun dalam satu ZIP dengan folder `Milestone1/` dan `Milestone4/`. Struktur GitHub baru ini dibuat tanpa menghapus folder lama `uts/`, `notebooks/`, `kode/`, atau `hasil/` agar jejak proyek terdahulu tetap tersedia.

## Perubahan model dan arah penelitian

- **Masalah/target:** prediksi jumlah unit terjual per minggu untuk deret produk–toko intermiten dan lumpy dari M5.
- **UTS:** LightGBM dan CatBoost dengan 24 fitur historis.
- **Milestone 4:** tiga fitur SHOS (`shos_q`, `shos_z`, `shos_forecast`); kandidat Random Forest; set fitur B0=24, B1=27, B2=12.
- **Hasil sementara:** SHOS menurunkan MAE numerik sekitar 0,76–0,88%; perbaikannya **kecil** dan beberapa RMSE rolling-origin memburuk.
- **Rencana selanjutnya:** analisis galat besar, kestabilan fitur dan model, serta evaluasi temporal tambahan; tidak mengubah dataset atau masalah.

## Kejujuran hasil dan keterbatasan

**Dua eksekusi berbeda, jangan digabung sebagai satu hasil:**

| Sumber bukti | MAE test RF B1 | F1 test RF B1 | Status |
|---|---:|---:|---|
| Screenshot Colab mahasiswa | 2,2311 | 0,8521 | Prediksi tingkat baris dari run ini **belum diunggah** |
| Run kontrol dengan alat bantu AI (13/13 sel) | 2,232495 | 0,852512 | 655.200 baris prediksi tersedia dalam **ZIP lengkap**, belum di GitHub |

Pada screenshot terbaru, B1 memperoleh MAE validasi terendah; pada run kontrol, B2 unggul tipis. Jangan menyatakan pemilihan B1/B2 stabil tanpa pemeriksaan lanjutan. Kode, konfigurasi, tabel ringkas dan manifest tercatat di [Milestone4](Milestone4/).

## Status file yang masih harus dilengkapi di GitHub

**PDF dan DOCX terbaru tersimpan di paket ZIP lengkap tetapi belum berada di folder milestone pada GitHub**, karena koneksi penulisan yang digunakan di sini mendukung pembuatan file teks/notebook/CSV tetapi tidak mengunggah PDF/DOCX biner dari penyimpanan kerja.

- [Unggah PDF Milestone 1](https://github.com/Nurcholiz-Liu/Akang-M5-SHOS-Machine-Learning/upload/main/Milestone1/laporan): `Laporan_Milestone1_UTS_Revisi_Final.pdf`.
- [Unggah Word dan PDF Milestone 4](https://github.com/Nurcholiz-Liu/Akang-M5-SHOS-Machine-Learning/upload/main/Milestone4/laporan): `Laporan_Milestone4_Akang_Audit_Terbaru.docx` dan `Laporan_Milestone4_Akang_Audit_Terbaru.pdf`.
- Data EDA yang berukuran besar disediakan pada ZIP lengkap. Upload data besar ke repositori publik tidak diwajibkan jika sumber, hash dan jalur reproduksinya jelas.
- Tangkapan layar asli Tahap 2–12 dan grafik F1 tersedia pada ZIP lengkap; unggah bukti yang diperlukan ke [Milestone4/bukti_output_colab](Milestone4/bukti_output_colab/) bila diwajibkan dosen.
- `prediksi_seluruh_varian.csv.gz` dari run **Colab mahasiswa** dan notebook .ipynb dengan output yang sama belum tersedia. Mohon jangan mengklaim audit terbit lengkap sebelum kedua file itu ada.

## Referensi dan aturan penggunaan AI

Daftar pustaka dan sumber dataset tercantum di [Milestone4/referensi](Milestone4/referensi/). AI digunakan sebagai alat bantu penyusunan/analisis dan run kontrol; hal itu **tidak menggantikan eksperimen dan pemahaman kelompok**. Jangan mengarang output atau mengubah data untuk menyesuaikan laporan.

Arsip penjelasan GitHub sebelumnya tetap tersedia pada [arsip_dokumentasi](arsip_dokumentasi/).
