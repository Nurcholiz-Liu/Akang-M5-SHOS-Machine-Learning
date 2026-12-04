"""Ekspor file bukti dari RUN COLAB YANG BARU selesai, bukan arsip lain.
Pakai di Colab setelah Tahap 12, satu sel:
exec(__import__('urllib.request').request.urlopen('https://raw.githubusercontent.com/Nurcholiz-Liu/Akang-M5-SHOS-Machine-Learning/main/scripts/ekspor_hasil_terbaru_colab.py').read().decode())
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,zipfile,sys
import pandas as pd
base=next((p for p in [Path('/content/UAS_Akang_Project/artifacts'),Path.cwd()/'artifacts',Path.cwd().parent/'artifacts'] if (p/'prediksi_seluruh_varian.csv.gz').is_file()),None)
if base is None:
    raise FileNotFoundError('CSV prediksi belum ada. Jalankan dulu Tahap 1-12 pada runtime yang sama.')
pred=base/'prediksi_seluruh_varian.csv.gz'
df=pd.read_csv(pred)
needed={'id','tanggal_mulai_minggu','model','fitur','periode','kelas_train','y','y_pred'}
if not needed.issubset(df.columns) or df[list(needed)].isna().any().any():
    raise ValueError('Kolom atau data prediksi tidak lengkap.')
if df.duplicated(['id','tanggal_mulai_minggu','model','fitur','periode']).any():
    raise ValueError('Duplikasi pasangan prediksi. Audit dihentikan.')
meta={'file':pred.name,'sha256':hashlib.sha256(pred.read_bytes()).hexdigest(),'jumlah_baris':len(df),'jumlah_varian':df.groupby(['model','fitur','periode']).ngroups,'tanggal_UTC':datetime.now(timezone.utc).isoformat(),'python':sys.version.split()[0],'status':'Bukti hasil CSV dari runtime ini, bukan bukti siapa yang menjalankan training.'}
print('Bukti prediksi:',json.dumps(meta,indent=2,ensure_ascii=False))
files=['prediksi_seluruh_varian.csv.gz','hasil_uji_uas.csv','hasil_validasi_uas.csv','hasil_per_kelas.csv','ablation_SHOS.csv','perbandingan_semua_model_fitur.csv','konfigurasi_eksperimen_UAS.json','tabel_f1_uas.csv','confusion_matrix_rf_shos.csv','kurva_f1_validasi_random_forest.csv','grafik_f1_uas.png','hasil_tuning_validasi.csv','feature_importance_train.csv','audit_f1_dan_sumber_prediksi.json']
target=base/'BUKTI_COLAB_RUN_TERBARU.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.writestr('manifest_run.json',json.dumps(meta,indent=2,ensure_ascii=False))
    for name in files:
        p=base/name
        if p.is_file(): z.write(p,arcname='artifacts/'+name)
print('ZIP tersimpan:',target)
print('Simpan juga notebook .ipynb melalui Colab > File > Download > Download .ipynb')
try:
    from google.colab import files as colabfiles
    colabfiles.download(str(target))
except ImportError:
    print('Selain Colab: unduh secara manual dari',target)
