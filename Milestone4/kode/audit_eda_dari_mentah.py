# -*- coding: utf-8 -*-
# Kode bersumber dari notebook proyek M5 SHOS; lihat notebook untuk markdown dan output.
# Periksa README.md untuk path data dan urutan eksekusi.

# ===== Sel kode 1 =====
from pathlib import Path
import json, hashlib, subprocess, sys
ROOT=Path.cwd().resolve()
if not (ROOT/'scripts').is_dir() and (ROOT.parent/'scripts').is_dir(): ROOT=ROOT.parent
assert (ROOT/'scripts/audit_mentah.py').exists(), 'Jalankan dari folder proyek yang memiliki scripts/.'
DATA=ROOT/'run_raw/M5_SHOS_EDA/data_mentah'
for f in ['sales_train_evaluation.csv.zip','calendar.csv','sell_prices.csv.zip']:
    p=DATA/f
    assert p.is_file(), f'Sumber belum tersedia: {p}'
    print(f'{f:33s} {p.stat().st_size:>12,} bytes  SHA256 {hashlib.sha256(p.read_bytes()).hexdigest()}')

# ===== Sel kode 2 =====
p=subprocess.run([sys.executable,str(ROOT/'scripts/audit_mentah.py')],cwd=str(ROOT),capture_output=True,text=True,check=True)
print(p.stdout[-3800:])
audit=json.loads((ROOT/'bukti/audit_mentah_ke_eda.json').read_text())
assert audit['n_series']==30490
assert audit['n_eligible_selected']==10766
assert audit['profile_category_differences']==0
print('AUDIT PROFIL LULUS')

# ===== Sel kode 3 =====
REBUILD_ALL=False  # Ubah menjadi True untuk memproses ulang 2.613.541 baris dari sumber mentah.
if REBUILD_ALL:
    p=subprocess.run([sys.executable,str(ROOT/'scripts/rekonstruksi_lengkap.py')],
                     cwd=str(ROOT),capture_output=True,text=True,check=True)
    print('EKSEKUSI PENUH:',p.stdout[-2300:])
else:
    print('MODE CEPAT: membaca hasil rekonstruksi penuh yang telah dieksekusi dan diaudit sebelumnya.')
verifikasi=json.loads((ROOT/'bukti/hasil_rekonstruksi_2_6juta_baris.json').read_text())
assert verifikasi['n_rows_compared']==2613541 and verifikasi['value_mismatches']==0
assert (ROOT/'hasil/EDA_Rekonstruksi/HASIL_EDA_M5_SHOS.zip').is_file()
print('Hasil audit seluruh baris:',verifikasi['n_rows_compared'],
      'baris, berbeda:',verifikasi['value_mismatches'])
print('Jalankan REBUILD_ALL=True untuk verifikasi ulang dari mentah pada runtime Anda.')

# ===== Sel kode 4 =====
import pandas as pd
kelas=pd.read_csv(ROOT/'bukti/audit_kelas_dari_mentah.csv')
print(kelas.to_string(index=False))
print('Nol harian (%) :',round(audit['daily_zeros_pct'],6))
print('Nol mingguan (%):',round(audit['weekly_zeros_pct'],6))
print('Pembagian waktu :',audit['split_weeks'])
print('Arsip hasil EDA direkonstruksi:',ROOT/'hasil/EDA_Rekonstruksi/HASIL_EDA_M5_SHOS.zip')
print('Kesimpulan: nilai dan seluruh baris mingguan cocok; byte/hash ZIP dapat berbeda karena kompresi.')
