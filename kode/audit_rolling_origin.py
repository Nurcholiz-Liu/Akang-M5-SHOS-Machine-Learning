# -*- coding: utf-8 -*-
# Kode bersumber dari notebook proyek M5 SHOS; lihat notebook untuk markdown dan output.
# Periksa README.md untuk path data dan urutan eksekusi.

# ===== Sel kode 1 =====
import json,hashlib,sys,subprocess,os
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path.cwd().resolve()
if not (ROOT/'scripts').is_dir() and (ROOT.parent/'scripts').is_dir(): ROOT=ROOT.parent
OUT=ROOT/'hasil'
assert (OUT/'rolling_origin_3fold_model.csv').is_file(), 'Jalankan scripts/rolling_shos.py untuk tiga fold.'
meta=json.loads((OUT/'rolling_origin_metode.json').read_text())
print('Split rolling:',meta['folds'])
print('Kohort:',meta['cohort_selection'])
print('Parameter tetap model:',meta['fixed_model_hyperparameters'])
print('Target UAS asli digunakan dalam rolling?',meta['original_UAS_validation_or_test_used'])

# ===== Sel kode 2 =====
RUN_FULL=False  # ubah menjadi True untuk verifikasi komputasi dari awal.
if RUN_FULL:
    for fold in [1,2,3]:
        env={**os.environ,'ONLY_FOLD':str(fold)}
        print('Menjalankan fold',fold,flush=True)
        subprocess.run([sys.executable,str(ROOT/'scripts/rolling_shos.py')],cwd=str(ROOT),env=env,check=True)
else:
    print('Menggunakan hasil 27 fit yang sudah tersimpan dan diaudit; set RUN_FULL=True untuk menghitung ulang.')

# ===== Sel kode 3 =====
d=pd.read_csv(OUT/'rolling_origin_3fold_model.csv')
assert len(d)==27 and set(d.fold)=={1,2,3}
assert d.groupby(['fold','model']).size().eq(3).all()
print('27 model-fit terverifikasi, jumlah observasi per fold:',d.groupby('fold').n_eval.first().to_dict())
print(d.pivot_table(index=['model','fold'],columns='varian',values='MAE').round(4).to_string())

# ===== Sel kode 4 =====
param=pd.read_csv(OUT/'peringkat_parameter_SHOS.csv')
assert len(param)==18
selected=param.iloc[0]
print('Parameter terbaik untuk SHOS point forecast berdasarkan fold 1–2:')
print(selected.to_string())
print('Seluruh 18 kombinasi:')
print(param.round(4).to_string(index=False))
print('Perhatikan: parameter terbaik pada baseline SHOS tidak wajib terbaik pada model regresi.')

# ===== Sel kode 5 =====
e=pd.read_csv(OUT/'variasi_error_dan_bootstrap_per_model.csv')
assert len(e)==6 and e.n_deret.eq(600).all()
cols=['model','periode','MAE_base','MAE_SHOS','deret_SHOS_membaik_pct','CI95_bootstrap_cluster_id_lower','CI95_bootstrap_cluster_id_upper']
print(e[cols].round(4).to_string(index=False))
print('Interval ini adalah bootstrap berpasangan per-ID; tidak menghapus keterbatasan penggunaan ulang test.')
