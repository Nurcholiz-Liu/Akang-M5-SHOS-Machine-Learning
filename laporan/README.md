# Berkas laporan dan status pengumpulan

**Dokumen hasil audit terbaru (4 Desember 2026):**
- `Laporan_Akang_Milestone4_Audit_Reproduksi_Terpisah.pdf`
- `Laporan_Akang_Milestone4_Audit_Reproduksi_Terpisah.docx`

Dokumen ini menjadi **81 halaman** setelah Lampiran J ditambahkan. Lampiran J mencatat secara eksplisit bahwa:
1. Output Colab terbaru menunjukkan Random Forest B1 MAE validasi 2,0277, test 2,2311, F1 0,8521.
2. Run All kontrol oleh AI berhasil 13/13 sel dengan 655.200 prediksi tetapi menghasilkan Random Forest B2 MAE validasi 2,026496, B1 MAE test 2,232495, F1 0,852512.
3. Angka dari dua run tidak boleh dicampur untuk menghitung R², galat per kelas, atau bootstrap.
4. Sampai CSV prediksi dan notebook hasil Colab terbaru tersedia, hasil analisis tingkat baris Colab terbaru belum dapat diklaim.

**Status GitHub:** PDF lama `Laporan_Milestone4_Akang_Final_Terverifikasi.pdf` sudah tersimpan di folder ini, tetapi **PDF versi 81 halaman belum diunggah**. Untuk memperbarui:
- Unduh laporan PDF terbaru dari percakapan ChatGPT.
- Kunjungi https://github.com/Nurcholiz-Liu/Akang-M5-SHOS-Machine-Learning/upload/main/laporan
- Unggah PDF terbaru dan klik **Commit changes**.
- Periksa bahwa PDF 81 halaman dapat dibuka; jangan menimpa status asal PDF lama sebelum versi terbaru tersedia.

Skrip ekspor bukti Colab: [scripts/ekspor_hasil_terbaru_colab.py](../scripts/ekspor_hasil_terbaru_colab.py). Notebook hasil eksekusi siswa .ipynb perlu diunduh secara terpisah dari menu Colab. Gunakan bukti yang benar-benar dijalankan dan dipahami kelompok.

PDF versi lama disimpan sebagai arsip, bukan laporan final yang terbaru.
