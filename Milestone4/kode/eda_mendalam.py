# -*- coding: utf-8 -*-
# Kode bersumber dari notebook proyek M5 SHOS; lihat notebook untuk markdown dan output.
# Periksa README.md untuk path data dan urutan eksekusi.

# ===== Sel kode 1 =====
from pathlib import Path
import hashlib, io, gzip, zipfile, json, sys, os
import numpy as np, pandas as pd
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else (Path('/content/UAS_Akang_Project') if Path('/content').exists() else Path.cwd())
DATA = ROOT/'data'; OUT = ROOT/'artifacts';DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
ZIPP = DATA/'HASIL_EDA_M5_SHOS.zip'
if not ZIPP.exists():
    try:
        from google.colab import files
        print('Unggah HASIL_EDA_M5_SHOS.zip yang diunduh dari notebook UTS 01')
        uploaded=files.upload()
        for name,bb in uploaded.items():
            if name.startswith('HASIL_EDA_M5_SHOS') and name.endswith('.zip'):
                ZIPP.write_bytes(bb);break
    except ImportError: pass
assert ZIPP.exists(), 'Data hasil EDA UTS belum ada. Taruh ZIP di folder data/.'
print('File:',ZIPP,'SHA256:',hashlib.sha256(ZIPP.read_bytes()).hexdigest(),'size:',ZIPP.stat().st_size)
print('Python:',sys.version.split()[0], 'pandas:',pd.__version__)


# ===== Sel kode 2 =====
with zipfile.ZipFile(ZIPP) as z:
    print('Daftar anggota ZIP:')
    for i in z.infolist(): print(f'{i.filename}: {i.file_size:,} bytes')
    summary = pd.read_csv(z.open('ringkasan_eda.csv'))
    kelas = pd.read_csv(z.open('jumlah_kelas_penjualan.csv'))
    week = pd.read_csv(z.open('pembagian_minggu_train_val_test.csv'))
    profile = pd.read_csv(io.BytesIO(gzip.decompress(z.read('profil_intermitensi_semua_produk_toko.csv.gz'))))
    raw = pd.read_csv(io.BytesIO(gzip.decompress(z.read('penjualan_mingguan_intermiten_lumpy.csv.gz'))),parse_dates=['tanggal_mulai_minggu'])
print('RINGKASAN EDA sebelumnya:')
print(summary.to_string(index=False))
print('Jumlah profil:',len(profile),'Jumlah baris mingguan terpilih:',len(raw))


# ===== Sel kode 3 =====
check=pd.DataFrame([{'item':'Produk unik pada data mentah','jumlah':3049,'definisi':'item_id'},{'item':'Toko','jumlah':10,'definisi':'store_id'},{'item':'Deret produk–toko seluruh data','jumlah':len(profile),'definisi':'id'},{'item':'Minggu kalender lengkap','jumlah':len(week),'definisi':'wm_yr_wk'},{'item':'Deret Intermittent+Lumpy','jumlah':raw['id'].nunique(),'definisi':'id terpilih dari TRAIN'},{'item':'Observasi mingguan terpilih','jumlah':len(raw),'definisi':'baris per (id,minggu)'}])
print(check.to_string(index=False))
assert len(profile)==30490 and len(week)==277 and raw['id'].nunique()==10766 and len(raw)==2613541


# ===== Sel kode 4 =====
print('Kolom data mingguan:',raw.columns.tolist())
print('Tipe kolom:',raw.dtypes.to_string())
print('Missing per kolom:')
print(raw.isna().sum().to_string())
print('Duplikat seri-minggu:',int(raw.duplicated(['id','tanggal_mulai_minggu']).sum()))
print('Nilai penjualan negatif:',int((raw.jumlah_terjual<0).sum()))
print('Contoh lima baris:')
print(raw.head(5).to_string(index=False))
assert raw['jumlah_terjual'].ge(0).all()
assert raw.duplicated(['id','tanggal_mulai_minggu']).sum()==0


# ===== Sel kode 5 =====
get=lambda label:float(summary.loc[summary.indikator.eq(label),'nilai'].iloc[0])
zero_daily=get('Persentase nol harian total')
zero_weekly=get('Persentase nol mingguan total')
zero_selected=float(raw.jumlah_terjual.eq(0).mean()*100)
print(pd.DataFrame([('Seluruh data, harian',zero_daily,'per (id,hari)'),('Seluruh data, mingguan',zero_weekly,'per (id,minggu)'),('Kandidat Intermittent + Lumpy, mingguan',zero_selected,'per (id,minggu)')],columns=['populasi','persentase_nol','denominator']).to_string(index=False))
print('Perubahan seluruh data harian -> mingguan:',round(zero_weekly-zero_daily,2),'percentage points; definisi observasi berubah.')


# ===== Sel kode 6 =====
print(kelas.to_string(index=False))
print('ADI/CV2 median per kelas:')
print(profile.groupby('kelas_train',observed=True).agg(seri=('id','size'),median_ADI=('ADI_train','median'),median_CV2=('CV2_train','median'),median_persen_nol_aktif=('proporsi_nol_train_aktif','median'),minggu_aktif=('minggu_aktif_train','median')).round(4).to_string())
assert kelas['jumlah_deret'].sum()==30490
print('Kandidat:',int(kelas.loc[kelas.kelas.isin(['Intermittent','Lumpy']),'jumlah_deret'].sum()))


# ===== Sel kode 7 =====
examples=profile.loc[profile.kelas_train.isin(['Intermittent','Lumpy'])].groupby('kelas_train',sort=False).head(1)
for _,record in examples.iterrows():
    ys=raw.loc[(raw.id==record.id)&(raw.split=='train'),'jumlah_terjual'].to_numpy()
    positive=ys[ys>0]
    adi=len(ys)/len(positive)
    cv2=float(positive.var(ddof=1)/(positive.mean()**2))
    print(record['kelas_train'], record.id, 'minggu aktif=',len(ys),'positif=',len(positive),'ADI ulang=',round(adi,6),'ADI profil=',round(record.ADI_train,6),'CV2 ulang=',round(cv2,6),'CV2 profil=',round(record.CV2_train,6))
    assert np.isclose(adi,record.ADI_train,rtol=1e-6)
    assert np.isclose(cv2,record.CV2_train,rtol=1e-6)


# ===== Sel kode 8 =====
print(week.groupby('split',sort=False).agg(n_minggu=('wm_yr_wk','size'),awal=('tanggal_mulai','min'),akhir=('tanggal_akhir','max')).to_string())
print('Kunci minggu berduplikasi:',int(week.wm_yr_wk.duplicated().sum()))
assert week.wm_yr_wk.is_unique
assert week.split.value_counts().to_dict()=={'train':193,'validation':42,'test':42}


# ===== Sel kode 9 =====
raw['kelas_train']=raw.id.map(profile.set_index('id')['kelas_train'])
by_split=raw.groupby(['split','kelas_train'],observed=True).agg(n=('jumlah_terjual','size'),total=('jumlah_terjual','sum'),rata_rata=('jumlah_terjual','mean'),simp_baku=('jumlah_terjual','std'),nol_pct=('jumlah_terjual',lambda v:float(v.eq(0).mean()*100))).reset_index()
print(by_split.round(4).to_string(index=False))
by_split.to_csv(OUT/'eda_uas_9_split_kelas.csv',index=False)


# ===== Sel kode 10 =====
catstat=raw.groupby(['cat_id','kelas_train'],observed=True).agg(n_seri=('id','nunique'),n=('jumlah_terjual','size'),rata_rata=('jumlah_terjual','mean'),nol_pct=('jumlah_terjual',lambda v:float(v.eq(0).mean()*100))).reset_index()
storestat=raw.groupby('store_id',observed=True).agg(n_seri=('id','nunique'),n=('jumlah_terjual','size'),rata_rata=('jumlah_terjual','mean'),nol_pct=('jumlah_terjual',lambda v:float(v.eq(0).mean()*100))).reset_index()
print('Per kategori/kelas:\n',catstat.round(3).to_string(index=False))
print('Per toko:\n',storestat.round(3).to_string(index=False))
catstat.to_csv(OUT/'eda_uas_10_kategori.csv',index=False);storestat.to_csv(OUT/'eda_uas_10_toko.csv',index=False)


# ===== Sel kode 11 =====
pos=raw[raw.jumlah_terjual.gt(0)]
q=pos.groupby(['split','kelas_train'],observed=True)['jumlah_terjual'].quantile([.5,.9,.95,.99]).unstack(-1).reset_index()
q.columns=['split','kelas_train','p50','p90','p95','p99']
print(q.round(3).to_string(index=False))
q.to_csv(OUT/'eda_uas_11_kuantil_penjualan_positif.csv',index=False)


# ===== Sel kode 12 =====
audit={'n_total_seri':len(profile),'n_seri_pilihan':int(raw.id.nunique()),'n_baris_pilihan':int(len(raw)),'persen_nol_mingguan_pilihan':float(raw.jumlah_terjual.eq(0).mean()*100),'train_minggu':int((week.split=='train').sum()),'validation_minggu':int((week.split=='validation').sum()),'test_minggu':int((week.split=='test').sum()),'na':int(raw.isna().sum().sum()),'duplikat':int(raw.duplicated(['id','tanggal_mulai_minggu']).sum())}
(OUT/'eda_uas_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('RANGKUMAN AUDIT EDA UAS:',json.dumps(audit,ensure_ascii=False,indent=2))
print('Lanjutkan ke notebook model UAS untuk eksperimen SHOS dan perbandingan tiga model.')

