# Kelompok Akang — Prediksi Penjualan Intermiten M5 Walmart

**Mata kuliah:** Pembelajaran Mesin  
**Masalah:** regresi jumlah unit penjualan per minggu untuk deret produk–toko intermiten dan lumpy  
**Dataset:** M5 Walmart (tidak diganti antar milestone)  
**Pendekatan tambahan:** fitur SHOS (*occurrence–size*, adaptasi), LightGBM, CatBoost, dan Random Forest.

> **Status audit 4 Desember 2026:** dokumen Word/PDF terbaru adalah `Laporan_Akang_Milestone4_Audit_Reproduksi_Terpisah` (81 halaman, Lampiran J). Audit terkontrol 13/13 sel berhasil mengulang 655.200 prediksi *run arsip*, tetapi tidak mereproduksi angka Random Forest yang terlihat di screenshot Colab terbaru. Karena itu hasil kedua eksekusi sengaja dipisahkan. [Rincian audit](hasil_eksekusi_mahasiswa/AUDIT_REPRODUKSI_2026-12-04.md). **PDF 81 halaman belum terunggah ke GitHub**; PDF berkas lain di folder laporan adalah versi sebelumnya. Arsip prediksi lengkap dari run Colab terbaru belum diterima sehingga R², galat per kelas, dan bootstrap run terbaru belum dapat diklaim.

> **Status publikasi:** Repositori dibuat dan diisi setelah eksperimen dikerjakan. Riwayat commit di sini mencatat pengarsipan dan pembaruan GitHub, **bukan** tanggal pelaksanaan masing-masing eksperimen. Hasil yang tersedia harus dibedakan dari eksekusi mandiri yang dilakukan mahasiswa.

## Berkas proyek sebelumnya (UTS)

- [Notebook EDA UTS](uts/01_EDA_Pemahaman_Dataset_Akang.ipynb)
- [Notebook model UTS](uts/02_Model_Evaluasi_Akang.ipynb)

Berkas UTS diarsipkan pada repositori ini **setelah** pengerjaan aslinya; tanggal commit bukan bukti waktu pelaksanaan UTS.

## Berkas yang sudah ada di repositori

- [EDA dari sumber mentah](notebooks/00_EDA_Dari_Mentah.ipynb) — kode dan pemeriksaan sumber M5.
- [EDA mendalam](notebooks/01_EDA_Mendalam.ipynb) — 12 langkah pemeriksaan data, nol penjualan, dan pembagian waktu.
- [Pemodelan 12 tahap — output eksekusi tersimpan](notebooks/02_Pemodelan_12_Tahap_RunAll_Bukti.ipynb) — SHOS, tuning, tiga algoritma × tiga set fitur, prediksi, F1 tambahan.
- [Audit rolling-origin](notebooks/03_Rolling_Origin_dan_SHOS.ipynb) — diagnostik tiga jendela dan sensitivitas parameter.
- [Kode Python](kode/) — salinan kode dari sel notebook untuk memudahkan penelusuran.
- [Hasil ringkas](hasil/) — tabel perbandingan metrik, F1 tambahan, rolling-origin, dan peringkat sebagian fitur.
- [Konfigurasi eksperimen utama](konfigurasi/eksperimen_UAS.json) — seed, split, parameter dan pemilihan fitur.
- [Skrip Run All dan verifikasi metrik](scripts/) — berjalan setelah input data tersedia.
- [Dependensi Python](requirements.txt).

**Catatan:** CSV di folder `hasil/` merupakan **ringkasan yang dibulatkan dari artefak eksperimen tersimpan**, bukan pengganti CSV prediksi lengkap. Jangan hitung ulang metrik presisi penuh dari angka ringkasan yang dibulatkan.

## Angka penting dan interpretasi

Data: 3.049 produk × 10 toko = 30.490 deret; 277 minggu lengkap; 10.766 kandidat Intermittent/Lumpy; sampel pemodelan 600 deret (300 per kelas). Pembagian kronologis: train 193 minggu, validasi 42, test 42.

Tiga set fitur: B0 = 24 fitur historis, B1 = 27 fitur (historis + 3 SHOS), B2 = 12 fitur terpilih berdasarkan training.

| Kriteria | Hasil |
|---|---|
| Model dipilih berdasarkan **MAE validasi terbaru** | Random Forest B1, MAE 2,0277 (nilai tercetak Colab) |
| MAE test terendah terbaru | Random Forest B1 + SHOS, MAE 2,2311 (nilai tercetak Colab) |
| RMSE test terendah | CatBoost B1 + SHOS, RMSE 4,589432 |
| R² test | Nilai arsip tersedia untuk beberapa model; **R² Random Forest terbaru belum dihitung ulang dari CSV prediksi baru** |
| Dampak SHOS pada test terbaru | Penurunan MAE sekitar 0,76–0,88% untuk tiga model |
| Hasil negatif rolling-origin | MAE membaik pada 9/9 perbandingan; RMSE memburuk pada 4/9 |

**Jangan menyatakan satu model unggul pada semua metrik.** Keputusan model didasarkan pada validasi; hasil test tidak digunakan untuk memilih ulang model. Analisis F1 adalah tugas tambahan untuk mendeteksi minggu berpenjualan positif, **bukan** metrik utama regresi.

## Cara menjalankan (setelah data dan skrip pendukung tersedia)

1. Unduh/siapkan tiga sumber M5 asli (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) sesuai dokumentasi sumber dataset.
2. Siapkan **`data/HASIL_EDA_M5_SHOS.zip`** yang dibuat dalam proyek UTS/rekonstruksi EDA. Berkas ini **belum disimpan di GitHub** karena ukurannya besar; arsip sumber lengkap berada dalam paket proyek terpisah.
3. Pastikan skrip rekonstruksi/audit yang dirujuk notebook 00 telah tersedia dalam folder `scripts/`. **Folder skrip pendukung tersebut belum seluruhnya dipublikasikan dalam commit awal ini.**
4. Instal paket: `python -m pip install -r requirements.txt`.
5. Buka notebook dari direktori akar proyek dengan Jupyter/VS Code; jalankan 00 → 01 → 02 → 03. Notebook 02 memiliki input ZIP EDA, sehingga akan gagal jika input belum tersedia.
6. Simpan notebook dengan output aktual dari eksekusi mahasiswa, catat versi pustaka, dan cek apakah angka sesuai tabel.
7. Jangan menganggap notebook 03 menjalankan seluruh pelatihan baru jika `RUN_FULL=False`; mode tersebut hanya mengaudit artefak yang sudah tersimpan.

**Status teknis sebelumnya:** eksekusi pemodelan 13/13 sel pernah berhasil dan 655.200 baris prediksi terarsip dapat diverifikasi. Percobaan *Run All* tambahan dari paket final terakhir sempat terhenti karena timeout/kernel. **Publikasi berkas di GitHub bukan bukti bahwa setiap anggota kelompok telah menjalankan ulang eksperimennya.**

## Catatan metodologis

- Rentang train, validasi, test harus terurut waktu; perubahan fitur tidak boleh memakai informasi target masa depan.
- Fitur SHOS adaptasi: `shos_q` = kecenderungan penjualan terjadi, `shos_z` = besaran ketika terjual, dan `shos_forecast = q × z`.
- Pemilihan parameter serta model menggunakan validasi. Periode test pernah digunakan dalam pekerjaan UTS, sehingga independensi evaluasi test lintas milestone terbatas.
- Eksperimen diagnostik rolling-origin di dalam periode train menggunakan prosedur berbeda, sehingga skor absolutnya tidak boleh disamakan dengan test utama.
- Kekurangan yang dilaporkan: perbaikan MAE kecil, beberapa RMSE memburuk, B2 tidak selalu unggul, dan perubahan parameter SHOS tidak selalu membantu.

## Bukti eksekusi Google Colab yang lebih baru (hasil utama)
Output program setelah run di Colab menunjukkan bahwa Random Forest **B1** menghasilkan MAE validasi 2,0277, lebih rendah daripada B2 2,0298; pada test B1 memperoleh MAE 2,2311 (B2 2,2335). Precision–recall–F1 untuk Random Forest B1 adalah 0,7933 / 0,9203 / 0,8521, dengan confusion matrix TN 4.415, FP 4.020, FN 1.337, TP 15.428.

**Pemisahan bukti:** notebook tersimpan di folder `notebooks/` merupakan arsip run pemodelan sebelumnya. Ringkasan Colab terbaru ada dalam folder [hasil_eksekusi_mahasiswa](hasil_eksekusi_mahasiswa/), disalin sesuai pembulatan output gambar. Kedua eksekusi tidak boleh dicampur sebagai satu hasil. **File prediksi penuh dan notebook hasil Run All terbaru belum diarsipkan di repositori**, sehingga R² dan galat per kelas Random Forest terbaru belum dikonfirmasi presisi penuh.

## Berkas yang masih perlu ditambahkan

- [ ] Unggah `laporan/Laporan_Akang_Milestone4_Audit_Reproduksi_Terpisah.pdf` (81 halaman). PDF lama sudah ada namun belum mencakup Lampiran J.
- [ ] Skrip audit dan rekonstruksi dari paket final (untuk eksekusi EDA dari data mentah).
- [ ] Berkas data input, atau tautan unduhan yang sah + manifest SHA-256 dan instruksi rekonstruksi.
- [ ] CSV prediksi lengkap **eksekusi Colab terbaru** beserta log yang cocok dengan screenshot dan notebook terbaru.
- [ ] Bukti `Run All` ulang oleh mahasiswa: unduh notebook .ipynb dan prediksi CSV dari run Colab yang sama (run kontrol asisten bukan pengganti).
- [ ] Untuk mengunduh artefak Colab dalam satu ZIP: jalankan [skrip ekspor bukti](scripts/ekspor_hasil_terbaru_colab.py) di akhir run.
- [ ] Jurnal pendukung cukup dicantumkan sebagai **referensi dan DOI**, tidak perlu mengunggah PDF berhak cipta.

## Penggunaan AI dan tanggung jawab penelitian

AI digunakan sebagai alat bantu dalam penulisan, penataan kode, audit data, dan penyusunan dokumentasi. Hasil numerik yang dilaporkan berasal dari artefak eksperimen dan audit komputasi, bukan angka yang dipilih untuk memperbesar performa. Mahasiswa tetap bertanggung jawab menjalankan, memeriksa, memahami, serta menjelaskan eksperimennya sendiri.
