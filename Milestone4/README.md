# Milestone 4 — Berkas utama untuk pengumpulan

Ini merupakan **kelanjutan Milestone 1** dengan dataset M5 Walmart dan target prediksi unit penjualan mingguan yang tetap sama.

## Tiga kelompok berkas utama

1. **[EDA](EDA/)** — dua notebook: pemeriksaan data mentah dan analisis mendalam. Notebook ini mendokumentasikan 30.490 deret, 277 minggu, 10.766 kandidat, dan pemilihan 600 sampel.
2. **[laporan](laporan/)** — Word dan PDF versi terbaru, berisi diagnosis awal, eksperimen A/B, bukti tabel/grafik, hasil yang membaik maupun memburuk, keterbatasan, dan rekomendasi tahap berikutnya. **PDF/Word terbaru belum terunggah ke GitHub**; petunjuk unggah ada di folder laporan.
3. **[kode](kode/)** — buka `02_Pemodelan_SHOS_Run_Kontrol.ipynb` untuk model dan evaluasi serta `03_Rolling_Origin_SHOS.ipynb` untuk pengujian diagnostik. `requirements.txt` memuat dependensi.

Folder tambahan di sini merupakan **arsip dan bukti pendukung**, tidak wajib dibaca berurutan untuk memahami penelitian. Berkas tidak dihapus agar riwayat eksperimen tetap dapat diperiksa.

## Hal penting untuk dosen

- Model awal LightGBM/CatBoost dipertahankan; pengembangan menggunakan SHOS dan Random Forest.
- SHOS menurunkan MAE pada percobaan yang dicatat, tetapi peningkatannya kecil. RMSE memburuk pada 4 dari 9 perbandingan rolling-origin.
- **Screenshot Colab mahasiswa:** Random Forest B1 validasi MAE 2,0277; test 2,2311; F1 0,8521.
- **Run kontrol AI:** Random Forest B1 test MAE 2,232495; F1 0,852512. Hasilnya berbeda sedikit dan tidak boleh dicampur sebagai satu eksekusi.
- Notebook `02_Pemodelan_SHOS_Run_Kontrol.ipynb` berisi output run kontrol, **bukan** bukti mahasiswa menjalankan model sendiri. Notebook dan CSV prediksi lengkap dari run Colab mahasiswa masih perlu diekspor untuk audit.
- Data M5 dan arsip `HASIL_EDA_M5_SHOS.zip` tersedia melalui paket proyek lengkap terpisah; **tidak disertakan dalam paket GitHub ringkas**.

**Status pengumpulan:** bukti pemodelan, EDA, dan kode tersedia, tetapi file PDF/Word terbaru masih perlu diunggah dan prediksi dari Colab mahasiswa masih perlu disimpan. Jangan mengklaim seluruh audit telah selesai.
