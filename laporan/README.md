# Laporan Milestone 4 — Revisi hasil eksekusi Colab

**File final saat ini untuk diunggah:**
- `Laporan_Akang_Milestone4_Revisi_Eksekusi_Colab.pdf` (79 halaman, termasuk Lampiran H bukti Tahap 2–12 dan F1 terbaru).
- `Laporan_Akang_Milestone4_Revisi_Eksekusi_Colab.docx` (versi dapat diedit).

**Status:** PDF/DOCX tersebut belum ada di GitHub karena koneksi unggah yang digunakan belum mendukung berkas biner dari penyimpanan model. Diperlukan unggah oleh pemilik repositori lewat **Add file → Upload files → Commit changes**:
https://github.com/Nurcholiz-Liu/Akang-M5-SHOS-Machine-Learning/upload/main/laporan

## Revisi analisis
Model dipilih berdasarkan MAE validasi dari eksekusi Colab terbaru: **Random Forest B1** (MAE validasi 2,0277; test 2,2311). Hasil F1 tambahan Random Forest 0,8521. Selisih terhadap arsip run sebelumnya diungkap, tidak ditimpa tanpa jejak.

Gambar output Tahap 2–12 berada di Lampiran H file laporan terbaru dan dalam ZIP final yang terpisah. File gambar asli dapat diunggah manual ke folder `hasil_eksekusi_mahasiswa/` jika dosen membutuhkan bukti terpisah.

**Batas verifikasi:** notebook .ipynb dan CSV prediksi terbaru yang diunduh setelah eksekusi mandiri belum tersedia di repo. Setelah kedua file diperoleh, jalankan skrip `scripts/audit_colab_terbaru.py` untuk memverifikasi R² dan metrik presisi penuh.
