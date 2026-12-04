# -*- coding: utf-8 -*-
# Kode bersumber dari notebook proyek M5 SHOS; lihat notebook untuk markdown dan output.
# Periksa README.md untuk path data dan urutan eksekusi.

# ===== Sel kode 1 =====
"""UAS Akang reproducible actual experiment. No test-set tuning. Run from project root.
Uses existing UTS EDA ZIP; does not modify or replace raw dataset/UTS results.
"""
from __future__ import annotations
import os, io, sys, zipfile, gzip, json, csv, hashlib, time, platform, warnings, copy
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import numpy as np
import pandas as pd
try:
    import lightgbm, catboost
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable,'-m','pip','install','-q','lightgbm','catboost'])
import sklearn, lightgbm, catboost
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor, early_stopping
from catboost import CatBoostRegressor

ROOT=Path.cwd().parent if Path.cwd().name=='notebooks' else (Path('/content/UAS_Akang_Project') if Path('/content').exists() else Path.cwd())
DATA=ROOT/'data'; OUT=ROOT/'artifacts'; OUT.mkdir(exist_ok=True,parents=True)
EDA_ZIP=DATA/'HASIL_EDA_M5_SHOS.zip'
SEED=42; LAGS=[1,2,3,4,8]; MAX_PER_CLASS=300
ALPHA_BASE=0.2; BETA_BASE=0.2; SPARSITY_K=0.1; TOP_BASE_K=9
SPLIT_LABELS=['train','validation','test']
np.random.seed(SEED)

def print_step(s):
    print('\n'+'='*90+'\n'+s+'\n'+'='*90, flush=True)

def json_safe(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x,Path): return str(x)
    if isinstance(x, (pd.Timestamp,)): return str(x)
    raise TypeError(f'Unsupported {type(x)}')



# ===== Sel kode 2 =====
print_step('TAHAP 1. Integritas sumber, versi library dan reproduksibilitas')
if not EDA_ZIP.is_file():
    try:
        from google.colab import files
        print('Unggah HASIL_EDA_M5_SHOS.zip dari notebook EDA UTS')
        uploaded=files.upload()
        DATA.mkdir(parents=True,exist_ok=True)
        for fname,bytes_ in uploaded.items():
            if fname.startswith('HASIL_EDA_M5_SHOS') and fname.endswith('.zip'):
                EDA_ZIP.write_bytes(bytes_);break
    except ImportError: pass
assert EDA_ZIP.is_file(), f'File belum tersedia: {EDA_ZIP}. Jalankan notebook 01 EDA dahulu.'
sha=hashlib.sha256(EDA_ZIP.read_bytes()).hexdigest()
print('EDA ZIP SHA256:',sha,'bytes:',EDA_ZIP.stat().st_size)
print('Versi python',sys.version.split()[0], 'pandas',pd.__version__, 'numpy',np.__version__, 'sklearn',sklearn.__version__, 'lightgbm',lightgbm.__version__, 'catboost',catboost.__version__)



# ===== Sel kode 3 =====
print_step('TAHAP 2. Baca hasil EDA UTS (profil, split waktu, penjualan mingguan)')
with zipfile.ZipFile(EDA_ZIP) as z:
    profile=pd.read_csv(io.BytesIO(gzip.decompress(z.read('profil_intermitensi_semua_produk_toko.csv.gz'))))
    week=pd.read_csv(z.open('pembagian_minggu_train_val_test.csv'))
    kelas=pd.read_csv(z.open('jumlah_kelas_penjualan.csv'))
    eda_summary=pd.read_csv(z.open('ringkasan_eda.csv'))
    df=pd.read_csv(io.BytesIO(gzip.decompress(z.read('penjualan_mingguan_intermiten_lumpy.csv.gz'))),
         usecols=['id','store_id','cat_id','tanggal_mulai_minggu','split','jumlah_terjual'],
         dtype={'id':'category','store_id':'category','cat_id':'category','split':'category','jumlah_terjual':'int32'},
         parse_dates=['tanggal_mulai_minggu'])
print('Profil:',len(profile),'seri; sampel mingguan:',len(df),'baris; jumlah klasifikasi:',len(kelas))
print(kelas.to_string(index=False))
print('Pembagian split minggu:',week['split'].value_counts().to_dict())
assert week['split'].value_counts().to_dict()=={'train':193,'validation':42,'test':42}
assert len(profile)==30490 and len(df)==2613541
assert int(kelas.loc[kelas.kelas.eq('Intermittent'),'jumlah_deret'].iloc[0])==8776
assert int(kelas.loc[kelas.kelas.eq('Lumpy'),'jumlah_deret'].iloc[0])==1990



# ===== Sel kode 4 =====
print_step('TAHAP 3. Data Understanding mendalam: kualitas, kelas, nol, unit dan cakupan')
raw_stats={
 'jumlah_seri_semua':int(profile.id.nunique()),
 'jumlah_seri_kandidat':int(df.id.nunique()),
 'baris_mingguan_kandidat':int(len(df)),
 'proporsi_nol_kandidat':float(df.jumlah_terjual.eq(0).mean()),
 'nilai_hilang_kandidat':int(df[['id','store_id','cat_id','tanggal_mulai_minggu','split','jumlah_terjual']].isna().sum().sum()),
 'nilai_negatif_kandidat':int(df.jumlah_terjual.lt(0).sum()),
 'duplikat_id_minggu':int(df.duplicated(['id','tanggal_mulai_minggu']).sum()),
 'seri_dengan_52minggu_aktif':int((profile.minggu_aktif_train>=52).sum()),
 'seri_dengan_min5minggu_positif':int((profile.minggu_positif_train>=5).sum()),
}
assert raw_stats['nilai_hilang_kandidat']==0 and raw_stats['nilai_negatif_kandidat']==0 and raw_stats['duplikat_id_minggu']==0
# EDA extended profile from TRAIN only, includes all 30,490 without using validation/test for selection
prof=profile.copy()
prof['jumlah_seri']=1
class_detailed=prof.groupby('kelas_train',observed=True).agg(n_seri=('id','size'),median_adi_train=('ADI_train','median'),median_cv2_train=('CV2_train','median'),median_nol_sesudah_aktif=('proporsi_nol_train_aktif','median'),median_minggu_aktif=('minggu_aktif_train','median'),median_minggu_positif=('minggu_positif_train','median')).reset_index()
class_detailed['proporsi_seri_pct']=class_detailed.n_seri / len(prof)*100
class_detailed.to_csv(OUT/'eda_profil_kelas.csv',index=False)
# profile candidates by product category/store; categorical unused periods not counted
candidates=prof[prof.kelas_train.isin(['Intermittent','Lumpy'])].copy()
for col in ['cat_id','store_id']:
    tab=pd.crosstab(candidates[col],candidates['kelas_train']).reset_index()
    tab['total']=tab.select_dtypes('number').sum(axis=1)
    tab.to_csv(OUT/f'eda_kandidat_per_{col}.csv',index=False)

# Candidate actual weekly distribution by split AND class, explain distribution shifts
id_to_class=prof.set_index('id')['kelas_train'].to_dict()
df['kelas_train']=df.id.astype(str).map(id_to_class).astype('category')
agg_df=(df.groupby(['split','kelas_train'],observed=True,sort=False)
    .agg(n_observasi=('jumlah_terjual','size'),n_seri=('id','nunique'),rata_rata_unit=('jumlah_terjual','mean'),median_unit=('jumlah_terjual','median'),simpangan_baku_unit=('jumlah_terjual','std'),proporsi_nol=('jumlah_terjual',lambda s:float(s.eq(0).mean())),total_unit=('jumlah_terjual','sum'))
    .reset_index())
agg_df.to_csv(OUT/'eda_distribusi_split_dan_kelas.csv',index=False)
per_cat=(df.groupby(['cat_id','kelas_train'],observed=True).agg(n_seri=('id','nunique'),n_observasi=('jumlah_terjual','size'),rata_rata_unit=('jumlah_terjual','mean'),proporsi_nol=('jumlah_terjual',lambda s:float(s.eq(0).mean()))).reset_index())
per_cat.to_csv(OUT/'eda_distribusi_kategori.csv',index=False)
raw_stats['by_split_terpilih']={str(k):int(v) for k,v in df['split'].value_counts().items()}
raw_stats['jumlah_toko_terpilih']=int(df.store_id.nunique());raw_stats['jumlah_kategori_terpilih']=int(df.cat_id.nunique())
print('Audit kandidat:',json.dumps(raw_stats,ensure_ascii=False,indent=2,default=json_safe))
print('\nTABEL EDA - kelas:\n',class_detailed.round(4).to_string(index=False))
print('\nTABEL EDA - distribusi per split:\n',agg_df.round(4).to_string(index=False))



# ===== Sel kode 5 =====
print_step('TAHAP 4. Reproduksi sampel UTS tepat 300+300 (seed 42)')
rng=np.random.default_rng(SEED)
ids=[]
for label in ['Intermittent','Lumpy']:
    eligible=sorted(profile.loc[profile.kelas_train.eq(label),'id'].astype(str).tolist())
    ids.extend(rng.choice(eligible,size=min(MAX_PER_CLASS,len(eligible)),replace=False).tolist())
sample=df.loc[df.id.astype(str).isin(ids),['id','store_id','cat_id','tanggal_mulai_minggu','split','jumlah_terjual','kelas_train']].copy()
for col in ['id','store_id','cat_id','split','kelas_train']:
    sample[col]=sample[col].astype(str)
sample.sort_values(['id','tanggal_mulai_minggu'],inplace=True,kind='stable')
sample.reset_index(drop=True,inplace=True)
assert sample.id.nunique()==600 and (sample.groupby('id')['kelas_train'].first().value_counts()==300).all()
profile.loc[profile.id.isin(ids),['id','kelas_train','ADI_train','CV2_train','minggu_aktif_train','minggu_positif_train']].to_csv(OUT/'profil_seri_sampel.csv',index=False)
print('Sampel 600 seri dan',len(sample),'baris sebelum fitur.')



# ===== Sel kode 6 =====
print_step('TAHAP 5. SHOS kausal: q (peluang), z (ukuran positif), q*z (forecast)')
def shos_online(y,alpha_base=ALPHA_BASE,beta_base=BETA_BASE,k=SPARSITY_K):
    """One-step-ahead SHOS-like recursion based on published occurrence/size equations.
    Strictly causal: features at t are prior state before processing y_t; adaptive sparsity uses prefix only.
    Simplifications relative to publication: q0=z0=0, first positive initializes z,
    optional recency boost omitted, period-by-period sparsity in lieu of fixed full-history sparsity.
    These changes are documented and must not be represented as an exact replication.
    """
    y=np.asarray(y,dtype=np.float64)
    q_arr=np.empty(len(y),dtype=np.float32);z_arr=np.empty(len(y),dtype=np.float32);f_arr=np.empty(len(y),dtype=np.float32)
    q=0.;z=0.;seen=0;positive=0
    for t,y_t in enumerate(y):
        q_arr[t]=q;z_arr[t]=z;f_arr[t]=q*z
        sparsity=1-positive/seen if seen else 0.
        a=alpha_base*(1-k*sparsity);b=beta_base*(1-k*sparsity)
        occ=float(y_t>0)
        q=b*occ+(1-b)*q
        if occ:
            if z==0.: z=float(y_t)
            else:z=a*float(y_t)+(1-a)*z
            positive+=1
        seen+=1
    return q_arr,z_arr,f_arr

series=[grp['jumlah_terjual'].to_numpy() for _,grp in sample.groupby('id',sort=False)]
shos_values=[shos_online(x) for x in series]
for j,kname in enumerate(['shos_q','shos_z','shos_forecast']):
    sample[kname]=np.concatenate([x[j] for x in shos_values])
assert np.isfinite(sample[['shos_q','shos_z','shos_forecast']].to_numpy()).all()
# causality proof: mutate current+future target -> past/current features unchanged
probe=series[0].copy();v0=shos_online(probe)
for pos in [0,min(10,len(probe)-1),min(50,len(probe)-1)]:
    changed=probe.copy();changed[pos:]+=123
    v1=shos_online(changed)
    assert all(np.array_equal(v0[j][:pos+1],v1[j][:pos+1]) for j in range(3)),f'SHOS leakage at pos={pos}'
print('Causal SHOS test PASS: changing y_t and future does not change SHOS features up to t.')



# ===== Sel kode 7 =====
print_step('TAHAP 6. Buat fitur historis dan input fitur (UTS vs SHOS)')
g=sample.groupby('id',sort=False)['jumlah_terjual']
for lag in LAGS:
    sample[f'lag_{lag}']=g.shift(lag)
for w in [4,8]:
    sample[f'rolling_mean_{w}']=g.transform(lambda s:s.shift(1).rolling(w,min_periods=w).mean())
    sample[f'rolling_zero_frac_{w}']=g.transform(lambda s:s.shift(1).eq(0).rolling(w,min_periods=w).mean())
sample['month']=sample['tanggal_mulai_minggu'].dt.month.astype('int8')
sample['week_of_year']=sample['tanggal_mulai_minggu'].dt.isocalendar().week.astype('int16')
sample=pd.get_dummies(sample,columns=['cat_id','store_id'],dtype=np.uint8)
base_features=[c for c in sample if c.startswith(('lag_','rolling_','cat_id_','store_id_'))]+['month','week_of_year']
shos_features=['shos_q','shos_z','shos_forecast']
sample=sample.dropna(subset=base_features).copy()
sample.reset_index(drop=True,inplace=True)
assert len(base_features)==24 and len(sample.id.unique())==600
samp_split=sample.groupby(['split','kelas_train']).agg(n_baris=('jumlah_terjual','size'),n_seri=('id','nunique'),rata_rata_target=('jumlah_terjual','mean'),proporsi_nol=('jumlah_terjual',lambda s:float(s.eq(0).mean()))).reset_index()
samp_split.to_csv(OUT/'eda_sampel_600_split_kelas.csv',index=False)
print('24 base + 3 SHOS = 27; sampel',len(sample),'rows:',sample.split.value_counts().to_dict())
print('SHOS sample:',sample[['id','tanggal_mulai_minggu','jumlah_terjual']+shos_features].head(12).to_string(index=False))

def rows(split):return sample.loc[sample.split.eq(split)]
train,val,test=[rows(s) for s in SPLIT_LABELS]
y_tr=train.jumlah_terjual.to_numpy(dtype=np.float32);y_val=val.jumlah_terjual.to_numpy(dtype=np.float32);y_te=test.jumlah_terjual.to_numpy(dtype=np.float32)
assert len(val)==len(test)==25200



# ===== Sel kode 8 =====
print_step('TAHAP 7. Metrik evaluasi, baseline dan peringkat awal')
def metrics(y,p,model,period,feat,group='semua'):
    p=np.maximum(0,np.asarray(p,dtype=float))
    y=np.asarray(y,dtype=float)
    err=y-p;denom=float(np.sum(y))
    return dict(model=model,periode=period,fitur=feat,kelompok=group,n=int(len(y)),total_unit=float(denom),MAE=float(np.abs(err).mean()),RMSE=float(np.sqrt(np.square(err).mean())),WAPE_persen=float(np.abs(err).sum()/denom*100) if denom>0 else None,bias_unit=float(err.mean()),MAE_nol=float(np.abs(err[y==0]).mean()) if (y==0).any() else None,MAE_positif=float(np.abs(err[y>0]).mean()) if (y>0).any() else None)
records=[]; predictions=[]
def log_pred(model_name,feat,period,part,pred):
    pp=np.maximum(0,np.asarray(pred,dtype=np.float32))
    records.append(metrics(part.jumlah_terjual.to_numpy(),pp,model_name,period,feat))
    # small row-level sample only for audit, but full predictions are required for traceability
    predictions.append(pd.DataFrame({'id':part.id.to_numpy(),'tanggal_mulai_minggu':part.tanggal_mulai_minggu.to_numpy(),'kelas_train':part.kelas_train.to_numpy(),'periode':period,'model':model_name,'fitur':feat,'y':part.jumlah_terjual.to_numpy(),'y_pred':pp}))
    for cls in ['Intermittent','Lumpy']:
        mask=part.kelas_train.to_numpy()==cls
        records.append(metrics(part.jumlah_terjual.to_numpy()[mask],pp[mask],model_name,period,feat,cls))

for period,part in [('validation',val),('test',test)]:
    for name,col in [('Baseline nol',None),('Baseline minggu lalu','lag_1'),('Baseline rata-rata 4 minggu','rolling_mean_4'),('SHOS point forecast','shos_forecast')]:
        pred=np.zeros(len(part)) if col is None else part[col].to_numpy(dtype=float)
        log_pred(name,'baseline',period,part,pred)
print('4 baseline (termasuk perkiraan SHOS) selesai.')



# ===== Sel kode 9 =====
print_step('TAHAP 8. Optimasi hyperparameter secara eksplisit: validation saja')
# pre-registered small search ranges: configurations evaluated ONLY on validation with standard base features.
TUNING={
 'LightGBM':[
  {'n_estimators':250,'learning_rate':0.05,'num_leaves':31,'min_child_samples':30},
  {'n_estimators':250,'learning_rate':0.05,'num_leaves':15,'min_child_samples':50}],
 'CatBoost':[
  {'iterations':250,'depth':6,'learning_rate':0.05,'l2_leaf_reg':3},
  {'iterations':250,'depth':4,'learning_rate':0.05,'l2_leaf_reg':5}],
 'RandomForest':[
  {'n_estimators':60,'max_depth':14,'min_samples_leaf':5,'max_features':0.8},
  {'n_estimators':80,'max_depth':12,'min_samples_leaf':10,'max_features':0.8}],
}

def make_model(name,params):
    if name=='LightGBM':
        return LGBMRegressor(**params,random_state=SEED,n_jobs=4,verbose=-1)
    if name=='CatBoost':
        return CatBoostRegressor(**params,loss_function='RMSE',random_seed=SEED,thread_count=4,verbose=False)
    if name=='RandomForest':
        return RandomForestRegressor(**params,random_state=SEED,n_jobs=4)
    raise ValueError(name)

def fit_model(name,params,features):
    mdl=make_model(name,params)
    if name=='LightGBM':
        mdl.fit(train[features].astype(np.float32),y_tr,eval_set=[(val[features].astype(np.float32),y_val)],eval_metric='l1',callbacks=[early_stopping(25,verbose=False)])
    elif name=='CatBoost':
        mdl.fit(train[features].astype(np.float32),y_tr,eval_set=(val[features].astype(np.float32),y_val),early_stopping_rounds=25,use_best_model=True,verbose=False)
    else:
        mdl.fit(train[features].astype(np.float32),y_tr)
    return mdl

tuning_rows=[];best_params={}
for name,grid in TUNING.items():
    for i,params in enumerate(grid,1):
        t0=time.perf_counter()
        mdl=fit_model(name,params,base_features)
        pred=mdl.predict(val[base_features].astype(np.float32))
        row=metrics(y_val,pred,name,'validation','base24')
        row.update(candidate=i,param_json=json.dumps(params,sort_keys=True),waktu_latih_s=round(time.perf_counter()-t0,2),selected=False)
        tuning_rows.append(row)
        print('TUNE',name,i,'MAE',round(row['MAE'],5),'WAPE',round(row['WAPE_persen'],4),'time',row['waktu_latih_s'],flush=True)
    valid=[r for r in tuning_rows if r['model']==name]
    winner=min(valid,key=lambda x:x['MAE'])
    winner['selected']=True
    best_params[name]=TUNING[name][winner['candidate']-1]
pd.DataFrame(tuning_rows).to_csv(OUT/'hasil_tuning_validasi.csv',index=False)



# ===== Sel kode 10 =====
print_step('TAHAP 9. Feature selection hanya dari data training')
selector=make_model('LightGBM',best_params['LightGBM'])
selector.set_params(importance_type='gain')
# No validation or test in feature selection training.
selector.fit(train[base_features+shos_features].astype(np.float32),y_tr)
imp=pd.DataFrame({'fitur':base_features+shos_features,'gain_penting':selector.feature_importances_.astype(float),'kelompok':['SHOS' if c in shos_features else 'historis' for c in base_features+shos_features]}).sort_values('gain_penting',ascending=False)
imp['ranking']=range(1,len(imp)+1)
imp.to_csv(OUT/'feature_importance_train.csv',index=False)
selected_base=[c for c in imp.fitur if c in base_features][:TOP_BASE_K]
selected=selected_base+shos_features
feature_sets={'B0_Historis_24':base_features,'B1_Historis_SHOS_27':base_features+shos_features,'B2_Seleksi_12':selected}
print('Top9 fitur dasar:',selected_base,'\nFitur SHOS wajib:',shos_features)
print('Penting: seleksi fitur di-fit pada TRAIN SAJA, bukan pada TEST.')



# ===== Sel kode 11 =====
print_step('TAHAP 10. Perbandingan terkontrol 3 model x 3 set fitur (test holdout)')
for name in ['LightGBM','CatBoost','RandomForest']:
    for feat_label,features in feature_sets.items():
        t0=time.perf_counter()
        mdl=fit_model(name,best_params[name],features)
        print('FIT',name,feat_label,'runtime_s=',round(time.perf_counter()-t0,2),flush=True)
        for period,part in [('validation',val),('test',test)]:
            pp=mdl.predict(part[features].astype(np.float32))
            log_pred(name,feat_label,period,part,pp)



# ===== Sel kode 12 =====
print_step('TAHAP 11. Export hasil murni hasil predict + audit SHOS ablation')
metrics_frame=pd.DataFrame(records)
metrics_frame.to_csv(OUT/'perbandingan_semua_model_fitur.csv',index=False)
pred_frame=pd.concat(predictions,ignore_index=True)
pred_frame.to_csv(OUT/'prediksi_seluruh_varian.csv.gz',index=False,compression='gzip')
metrics_frame.query("kelompok=='semua' and periode=='validation'").sort_values(['MAE']).to_csv(OUT/'hasil_validasi_uas.csv',index=False)
metrics_frame.query("kelompok=='semua' and periode=='test'").sort_values(['MAE']).to_csv(OUT/'hasil_uji_uas.csv',index=False)
metrics_frame.query("kelompok!='semua'").to_csv(OUT/'hasil_per_kelas.csv',index=False)

ablation=[]
for name in ['LightGBM','CatBoost','RandomForest']:
    for per in ['validation','test']:
        old=metrics_frame.query("model==@name and periode==@per and fitur=='B0_Historis_24' and kelompok=='semua'").iloc[0]
        new=metrics_frame.query("model==@name and periode==@per and fitur=='B1_Historis_SHOS_27' and kelompok=='semua'").iloc[0]
        selec=metrics_frame.query("model==@name and periode==@per and fitur=='B2_Seleksi_12' and kelompok=='semua'").iloc[0]
        ablation.append({'model':name,'periode':per,'MAE_base':old.MAE,'MAE_plus_SHOS':new.MAE,'MAE_selected':selec.MAE,'delta_MAE_SHOS_minus_base':new.MAE-old.MAE,'persen_perubahan_MAE_SHOS':(new.MAE-old.MAE)/old.MAE*100,'WAPE_base':old.WAPE_persen,'WAPE_plus_SHOS':new.WAPE_persen,'delta_WAPE_pp':new.WAPE_persen-old.WAPE_persen})
pd.DataFrame(ablation).to_csv(OUT/'ablation_SHOS.csv',index=False)

# summary counts and data integrity checks
edata={'profil':raw_stats,'sampel_600_sebelum_fitur':int(len(ids)), 'n_baris_setelah_fitur':int(len(sample)), 'n_train':int(len(train)), 'n_validation':int(len(val)), 'n_test':int(len(test)), 'total_fitur_base':len(base_features), 'total_fitur_SHOS':len(shos_features), 'feature_sets':feature_sets,
     'n_kandidat':int(len(candidates)), 'kelas':kelas.to_dict('records'), 'ringkasan_mingguan_terpilih':agg_df.to_dict('records'), 'summary_series':class_detailed.where(pd.notnull(class_detailed),None).to_dict('records')}
(OUT/'ringkasan_eda_uas.json').write_text(json.dumps(edata,ensure_ascii=False,indent=2,default=json_safe),encoding='utf-8')
config={'nama_proyek':'Akang UAS M5 intermittent demand: SHOS causal ablation',
  'dataset':'M5 Walmart (sumber UTS tidak diubah)', 'eda_zip_sha256':sha,
  'python':sys.version.split()[0], 'package_versions':{'pandas':pd.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'lightgbm':lightgbm.__version__,'catboost':catboost.__version__},
  'seed':SEED,'sample_per_class':MAX_PER_CLASS, 'split_minggu':{'train':193,'validation':42,'test':42},
  'tuning_grid':TUNING,'selected_tuning_parameters':best_params,
  'shos':{'alpha_base':ALPHA_BASE,'beta_base':BETA_BASE,'k':SPARSITY_K,
   'formulation':'Causal one-step update; rolling-prefix sparsity rather than full-series; q0=z0=0; z initialized with first positive; no optional recency boost. This is a transparent adaptation, not an exact reproduction of original SHOS paper.'},
  'feature_sets':feature_sets,'top_base_k':TOP_BASE_K,
  'feature_selection':'LightGBM importance trained on TRAIN only (all 27 features); 9 top historical + 3 mandatory SHOS; select on training. Validation used for tuning, not test.',
  'leakage_tests':{'current_future_perturbation_SHOS':True,'full_week_chronological_split':True,'train_only_ADI_CV2':True},
  'experiment_constraints':'Test has never been used to select hyperparameters/features; final per-feature-set comparisons are descriptive, not tuned on test.'}
(OUT/'konfigurasi_eksperimen_UAS.json').write_text(json.dumps(config,ensure_ascii=False,indent=2,default=json_safe),encoding='utf-8')
print('\nHASIL ABLASI:\n',pd.DataFrame(ablation).round(4).to_string(index=False))
print('\nHASIL UJI:\n',metrics_frame.query("kelompok=='semua' and periode=='test'").sort_values('MAE')[['model','fitur','MAE','RMSE','WAPE_persen','bias_unit']].round(4).to_string(index=False))
print('\nSaved files:',*sorted(x.name for x in OUT.iterdir() if x.is_file()),sep='\n - ')


# ===== Sel kode 13 =====
# TAHAP 12 — Tambahan: F1 kejadian penjualan, tersambung langsung dari Tahap 11.
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from IPython.display import display

# Gunakan berkas prediksi yang ditulis Tahap 11 sebagai satu sumber audit.
# Pembacaan ulang menghindari perbedaan antara dataframe di memori dan berkas ekspor.
import hashlib, json
lokasi = OUT / 'prediksi_seluruh_varian.csv.gz'
if not lokasi.is_file():
    raise FileNotFoundError('Jalankan Tahap 1–11 dahulu agar prediksi tersimpan: ' + str(lokasi))
sumber_f1 = pd.read_csv(lokasi)
prediksi_sha256 = hashlib.sha256(lokasi.read_bytes()).hexdigest()
print('Audit sumber F1: total baris =', len(sumber_f1), '; SHA256 =', prediksi_sha256)

kolom_wajib = {'model', 'fitur', 'periode', 'y', 'y_pred'}
assert kolom_wajib.issubset(sumber_f1.columns), 'Kolom prediksi Tahap 11 tidak lengkap.'
sub = sumber_f1.loc[sumber_f1['fitur'].eq('B1_Historis_SHOS_27')].copy()
ambang = np.round(np.arange(0, 5.01, 0.05), 2)  # satuan unit, BUKAN probabilitas

def hitung_f1(data, threshold):
    aktual = (data['y'].to_numpy() > 0)
    perkiraan = (data['y_pred'].to_numpy() >= threshold)
    return precision_recall_fscore_support(aktual, perkiraan, average='binary', zero_division=0)[:3]

baris, kurva_semua = [], []
for nama in ['LightGBM', 'CatBoost', 'RandomForest']:
    val_f1 = sub.loc[sub['model'].eq(nama) & sub['periode'].eq('validation')]
    test_f1 = sub.loc[sub['model'].eq(nama) & sub['periode'].eq('test')]
    assert len(val_f1) > 0 and len(test_f1) > 0, f'Prediksi validation/test tidak lengkap: {nama}'
    kurva = np.array([hitung_f1(val_f1, b) for b in ambang])
    # Pilih HANYA dari VALIDASI; evaluasi TEST tidak dipakai untuk mencari threshold.
    indeks = int(np.argmax(kurva[:, 2]))
    batas = float(ambang[indeks])
    precision, recall, f1 = hitung_f1(test_f1, batas)
    baris.append({'Model': nama, 'Threshold_validasi_unit': batas,
                  'Precision_test': precision, 'Recall_test': recall,
                  'F1_test': f1, 'Jumlah_test': len(test_f1)})
    if nama == 'RandomForest':
        kurva_rf = kurva
        threshold_rf = batas
        test_rf = test_f1

hasil_f1 = pd.DataFrame(baris)
OUT.mkdir(parents=True, exist_ok=True)
hasil_f1.to_csv(OUT / 'tabel_f1_uas.csv', index=False)
kurva_df = pd.DataFrame({'threshold_unit': ambang,
                         'precision_validation': kurva_rf[:,0],
                         'recall_validation': kurva_rf[:,1],
                         'f1_validation': kurva_rf[:,2]})
kurva_df.to_csv(OUT / 'kurva_f1_validasi_random_forest.csv', index=False)

print('TABEL HASIL TEST — KLASIFIKASI TAMBAHAN TERJUAL vs TIDAK TERJUAL')
display(hasil_f1.round(4))
cm = confusion_matrix(test_rf['y'] > 0, test_rf['y_pred'] >= threshold_rf, labels=[False, True])
cm_df = pd.DataFrame(cm, index=['Aktual nol', 'Aktual positif'],
                     columns=['Prediksi nol', 'Prediksi positif'])
cm_df.to_csv(OUT / 'confusion_matrix_rf_shos.csv')
# Jejak auditor: hash prediksi, jumlah baris, hasil lengkap dan matriks kebingungan.
audit_f1 = {
    'sumber_prediksi': lokasi.name,
    'sha256_prediksi': prediksi_sha256,
    'n_baris_prediksi': int(len(sumber_f1)),
    'fitur': 'B1_Historis_SHOS_27',
    'pemilihan_ambang': 'argmax F1 di validation; test hanya evaluasi',
    'grid_ambang_unit': {'awal': 0.0, 'akhir': 5.0, 'langkah': 0.05},
    'hasil_test': hasil_f1.to_dict(orient='records'),
    'confusion_matrix_randomforest': cm_df.to_dict()
}
(OUT / 'audit_f1_dan_sumber_prediksi.json').write_text(
    json.dumps(audit_f1, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'Confusion matrix RandomForest + SHOS (threshold validasi {threshold_rf:.2f} unit):')
display(cm_df)

# Satu grafik yang relevan: kurva VALIDASI di kiri, tabel TEST di kanan.
fig, (ax, ax_tabel) = plt.subplots(1, 2, figsize=(13, 4.8),
                                  gridspec_kw={'width_ratios': [1.18, 1.0]})
ax.plot(ambang, kurva_rf[:,0], label='Precision validasi', linewidth=2)
ax.plot(ambang, kurva_rf[:,1], label='Recall validasi', linewidth=2)
ax.plot(ambang, kurva_rf[:,2], label='F1 validasi', linewidth=2)
ax.axvline(threshold_rf, linestyle='--', color='black', alpha=.75,
           label=f'Threshold terpilih: {threshold_rf:.2f} unit')
ax.set(xlabel='Threshold prediksi (unit penjualan)', ylabel='Skor 0–1',
       title='Random Forest + SHOS — VALIDASI', xlim=(0,5), ylim=(0,1.02))
ax.grid(alpha=.20)
ax.legend(fontsize=8, loc='best')
ax_tabel.axis('off')
sel = [[r.Model, f'{r.Threshold_validasi_unit:.2f}',
        f'{r.Precision_test:.4f}', f'{r.Recall_test:.4f}', f'{r.F1_test:.4f}']
       for r in hasil_f1.itertuples(index=False)]
t = ax_tabel.table(cellText=sel, colLabels=['Model','Ambang','Precision','Recall','F1'],
                   cellLoc='center', loc='center', colWidths=[.30,.15,.18,.18,.15])
t.auto_set_font_size(False)
t.set_fontsize(9)
t.scale(1.0,1.8)
ax_tabel.set_title('Hasil TEST (threshold dipilih dari validasi)', pad=16)
fig.suptitle('Analisis tambahan: deteksi kejadian penjualan mingguan', fontsize=13)
fig.tight_layout(rect=[0,.01,1,.94])
fig.savefig(OUT / 'grafik_f1_uas.png', dpi=180, bbox_inches='tight')
plt.show()
print('Tersimpan di', OUT, ': tabel_f1_uas.csv, kurva_f1_validasi_random_forest.csv,',
      'confusion_matrix_rf_shos.csv, audit_f1_dan_sumber_prediksi.json, grafik_f1_uas.png')

