# Status revisi Final Project UAS - 15 Desember 2026

Repository ini merupakan kelanjutan proyek UTS, **bukan proyek baru**. Dataset tetap M5 Walmart, unit analisis produk-toko-minggu, target regresi jumlah unit terjual. UTS menguji baseline, LightGBM dan CatBoost; umpan balik UTS meminta interpretasi EDA yang lebih tajam dan prosedur sebelum hasil.

## Koreksi berdasarkan feedback dosen
- Laporan utama menggunakan urutan 12 bagian sesuai instruksi UAS, dengan penjelasan UTS -> UAS, temuan EDA -> keputusan eksperimen, prosedur -> output -> interpretasi.
- UAS menambahkan RandomForestRegressor, tiga fitur SHOS (q, z, q*z), seleksi fitur berbasis TRAIN, dan tiga konfigurasi fitur B0 (24), B1 (27), B2 (12).
- Hasil utama yang dipakai dalam revisi adalah **arsip run kontrol notebook**, tidak mencampur hasil Colab lain. MAE validation Random Forest B2 = 2.0265; B1 = 2.0268. MAE test B1 = 2.2325; B2 = 2.2328. Pemilihan B2 mengikuti validation, bukan test.
- Output notebook tersimpan berasal dari eksekusi sebelumnya. Tidak boleh diklaim sebagai hasil eksekusi ulang notebook yang baru direvisi.

## Berkas dan verifikasi yang masih harus dilakukan
1. Unggah PDF laporan utama; tautkan folder OneDrive berizin baca di dalam PDF, jangan memaksa dosen mengunduh ZIP.
2. Unggah empat notebook revisi yang memperjelas UTS dan UAS, berikut requirements dan tabel perbandingan.
3. Pastikan arsip data hasil UTS `HASIL_EDA_M5_SHOS.zip` tersedia; ZIP tugas yang dikirim untuk revisi tidak memuatnya.
4. Jalankan kembali notebook UTS EDA -> UTS Model -> UAS EDA -> UAS Model. Catat hash input, keluaran CSV, konfigurasi, dan metrik.
5. Jika Run All menghasilkan angka berbeda, revisi PDF sesuai run final; jangan gabungkan dua sumber angka.

Dokumen ini hanya **catatan status perbaikan**. Penyertaan catatan ini bukan bukti bahwa notebook revisi dan PDF terbaru sudah diunggah atau Run All berhasil.
