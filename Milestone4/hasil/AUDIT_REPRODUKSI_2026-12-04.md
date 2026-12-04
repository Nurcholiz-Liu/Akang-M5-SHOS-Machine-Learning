# Audit reproduksi independen — 4 Desember 2026

## Hasil yang benar-benar dieksekusi
- 13/13 sel notebook model dijalankan ulang dari kernel baru menggunakan SHA256 input `d89b24fd3ebe12bd8b67c6161495359d40b47de7cf5044d8d0b32c1f6c61ece9`.
- Total 655.200 baris prediksi. SHA256 **CSV setelah dekompresi**: `aad6735757cc216e17f4e8b1468e385e49cc53ee980e0a8953c05ca9f63ef682`; sama dengan CSV arsip sebelumnya.
- Perangkat lunak: Python 3.13.5, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, LightGBM 4.6.0, CatBoost 1.2.8.
- **Run kontrol:** Random Forest B1 MAE validasi 2,026781, test 2,232495; B2 MAE validasi 2,026496, test 2,232844; F1 B1 test 0,852512.
- Run kontrol B1 test R² 0,766531; MAE Intermittent 1,97630 (n=12600), Lumpy 2,48869 (n=12600), minggu nol 1,13017 (n=8435), minggu positif 2,78711 (n=16765).
- Run kontrol saja: 64,5% dari 600 deret membaik; bootstrap 2000 kali (seed 42), mean improvement B0-B1 = 0,0183428 unit dan interval persentil 95% = [0,007705; 0,028837] unit.

## Bukti run terbaru di Colab: **BELUM SAMA dengan kontrol**
Output yang tercetak pada Colab melaporkan RF B1 MAE validasi **2,0277** dan test **2,2311**, RF B2 validasi **2,0298**, test **2,2335**, dan F1 RF **0,8521**. Foto tabel tersebut **tidak** menyediakan semua nilai `y,y_pred` untuk menghitung ulang R², galat kelompok, dan bootstrap. Jangan salin hasil turunan run kontrol menjadi metrik run Colab!

Pemilihan model berdasarkan validasi berubah: B1 pada output Colab, B2 pada run kontrol. Keduanya hanya terpisah ~0,001–0,002 unit. Jangan klaim pemilihan fitur B1 vs B2 stabil antar-eksekusi atau mengarang penyebab perbedaan (informasi lingkungan run Colab belum lengkap).

## Status file
- README, notebook terdahulu, skrip audit dan CSV ringkas sudah terunggah.
- PDF yang saat ini tersimpan di `laporan/` adalah laporan versi lama.
- Versi Word/PDF terbaru **81 halaman**: `Laporan_Akang_Milestone4_Audit_Reproduksi_Terpisah`, mencakup Lampiran J; **BELUM TERUNGGAH ke GitHub**. Tautan untuk mengunggah: https://github.com/Nurcholiz-Liu/Akang-M5-SHOS-Machine-Learning/upload/main/laporan
- Prediksi full + notebook dengan output dari **run Colab mahasiswa** juga **belum** diterima. Berkas ini diperlukan untuk menuntaskan audit terkini.

## Tanggung jawab akademik
Eksperimen kontrol dijalankan dengan alat bantu AI. Ini bukan bukti bahwa mahasiswa telah menjalankannya atau memahami tiap keputusan. Pengerjaan dan pembuktian mandiri tetap harus dilakukan oleh mahasiswa sesuai ketentuan dosen.
