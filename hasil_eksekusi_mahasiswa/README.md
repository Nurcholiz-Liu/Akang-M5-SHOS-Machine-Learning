# Bukti eksekusi Google Colab (run terbaru)

Ini adalah **transkripsi dari output program** yang tampil pada eksekusi Colab terbaru. Angka disimpan sesuai empat desimal yang terlihat, bukan angka float penuh dari CSV prediksi.

## Temuan keputusan model
- Random Forest B0: MAE validasi 2,0457; test 2,2508.
- Random Forest B1 (24 fitur historis + 3 SHOS): **MAE validasi 2,0277**, test **2,2311**.
- Random Forest B2 (12 fitur): MAE validasi 2,0298; test 2,2335.
- Karena pemilihan model ditentukan oleh validasi, konfigurasi terpilih dari run baru adalah **Random Forest B1**, bukan B2.
- Random Forest B1 F1 test 0,8521; TN 4.415, FP 4.020, FN 1.337, TP 15.428.
- Selisih MAE relatif terhadap B0 sekitar 0,88%; bukan peningkatan besar.
- Analisis rolling-origin yang tersimpan berasal dari eksperimen diagnostik **berbeda**, bukan run Colab terbaru.

## Bukti visual

Seluruh 12 gambar output Tahap 2–12 dan grafik F1 disertakan dalam **Lampiran H laporan Word/PDF** yang diperbarui serta dalam ZIP paket final. Gambar biner belum didorong ke repositori ini. Jangan mengklaim file tersebut sudah tersimpan di GitHub sebelum diunggah dan commit dapat dibuka.

## Syarat audit presisi penuh
- [ ] Unduh `.ipynb` dari Colab setelah seluruh sel selesai.
- [ ] Unduh `prediksi_seluruh_varian.csv.gz` dari run yang sama.
- [ ] Unduh `hasil_uji_uas.csv`, `hasil_validasi_uas.csv` dan `ablation_SHOS.csv`.
- [ ] Jalankan `python scripts/audit_colab_terbaru.py prediksi_seluruh_varian.csv.gz`.
- [ ] Cocokkan metrik presisi penuh, termasuk R², dengan laporan dan perbarui angka jika perlu.
- [ ] Simpan notebook hasil eksekusi mandiri berikut output dan bukti commit.

**Status:** Output gambar telah tersedia; file prediksi full baru belum ada pada repositori. Hasil sebelumnya diarsipkan terpisah untuk keterlacakan, bukan ditampilkan sebagai hasil run terbaru.
