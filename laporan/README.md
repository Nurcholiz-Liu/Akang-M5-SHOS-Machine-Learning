# Status sinkronisasi laporan dan eksperimen — 4 Desember 2026

Dokumen laporan **terbaru hasil audit inkonsistensi** bernama:
- `Laporan_Akang_Milestone4_Final_Konsisten_Sumber.pdf`
- `Laporan_Akang_Milestone4_Final_Konsisten_Sumber.docx`

**PERHATIAN:** PDF `Laporan_Milestone4_Akang_Final_Terverifikasi.pdf` yang sudah ada pada folder ini merupakan **versi sebelumnya**, bukan laporan revisi final di atas. Jangan diklaim sebagai file yang telah sinkron dengan audit terakhir.

Laporan terbaru telah memperbaiki:
1. Hasil utama Random Forest B1 MAE validasi 2,0277; MAE test 2,2311; F1 terbaru 0,8521.
2. F1 arsip terdahulu 0,8525 dan confusion matrix historis dipisahkan dari output Colab terbaru.
3. Tabel analisis per kelas dan minggu nol/positif tidak memakai metrik arsip sebagai hasil terbaru.
4. R² Random Forest B1/B2 terbaru serta interval galat per deret baru ditandai belum dihitung dari CSV prediksi terbaru.
5. Ditambahkan matriks bukti per metrik pada Lampiran I.
6. Aturan threshold positif dari output regresi adalah `y_pred >= threshold`, bukan `>`.

## Cara menuntaskan unggah PDF
1. Unduh PDF laporan terbaru dari ChatGPT (tautan ada di jawaban penyelesaian revisi).
2. Kunjungi: https://github.com/Nurcholiz-Liu/Akang-M5-SHOS-Machine-Learning/upload/main/laporan
3. Pilih `Laporan_Akang_Milestone4_Final_Konsisten_Sumber.pdf`.
4. Simpan melalui **Commit changes**, lalu pastikan PDF baru muncul di folder ini.
5. Jangan menghapus versi lama jika diperlukan sebagai jejak audit; cukup tandai sebagai versi sebelumnya.

## Status reproduksi lengkap
Belum ada di repositori **CSV prediksi per baris dari run Colab terbaru** dan notebook .ipynb hasil run mandiri yang sesuai screenshot. Karena itu, perhitungan MAE per kelas, MAE minggu nol/positif, R² Random Forest terbaru serta bootstrap **belum dapat diklaim**. Setelah file prediksi yang benar tersedia, jalankan `scripts/audit_colab_terbaru.py` dan bandingkan metriknya.

Output terdahulu dan screenshot terbaru adalah dua run terpisah, tidak boleh dicampur untuk menghitung metrik turunan. Ini bukan kekurangan untuk ditutupi dengan angka dari arsip lain.
