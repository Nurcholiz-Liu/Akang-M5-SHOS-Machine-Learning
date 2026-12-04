"""Recalculate regression and auxiliary F1 metrics from a NEW exported predictions CSV.
Usage: python scripts/audit_colab_terbaru.py /path/to/prediksi_seluruh_varian.csv.gz
Keep source CSV from the same completed Colab run; never replace predictions to match a report.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, precision_score, recall_score, f1_score, confusion_matrix

if len(sys.argv) < 2:
    raise SystemExit("Argumen dibutuhkan: lokasi prediksi_seluruh_varian.csv.gz dari run terbaru")
path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Data prediksi tidak ditemukan: {path}")

df = pd.read_csv(path)
cols = {"id", "tanggal_mulai_minggu", "kelas_train", "model", "fitur", "periode", "y", "y_pred"}
assert cols.issubset(df), cols - set(df.columns)
keys = ["id", "tanggal_mulai_minggu", "model", "fitur", "periode"]
assert not df.duplicated(keys).any(), "Duplikasi kunci prediksi: audit dihentikan"


data = []
for (model, fitur, periode), group in df.groupby(["model", "fitur", "periode"]):
    y = group["y"].to_numpy(dtype=float)
    y_pred = group["y_pred"].to_numpy(dtype=float)
    err = y - y_pred
    data.append(dict(
        model=model, fitur=fitur, periode=periode, N=len(y),
        MAE=float(np.mean(np.abs(err))),
        RMSE=float(np.sqrt(np.mean(err**2))),
        WAPE_persen=float(100 * np.abs(err).sum() / y.sum()) if y.sum() else np.nan,
        R2=float(r2_score(y, y_pred))
    ))
result = pd.DataFrame(data).sort_values(["periode", "MAE"])
# Segmentation MUST be recomputed from predictions of THIS SAME run.
grouped = df[df.fitur.astype(str).str.match(r"^B[012]")].copy()
def metrik_grup(g):
    actual = g.y.to_numpy(float)
    pred = g.y_pred.to_numpy(float)
    diff = abs(actual - pred)
    return pd.Series(dict(
        N=len(g),
        MAE=diff.mean(),
        RMSE=np.sqrt(np.mean((actual - pred)**2)),
        WAPE_persen=100 * diff.sum() / actual.sum() if actual.sum() else np.nan,
        R2=r2_score(actual, pred) if len(g)>1 and np.var(actual)>0 else np.nan
    ))
byclass = grouped.groupby(["model","fitur","periode","kelas_train"]).apply(metrik_grup,include_groups=False).reset_index()
byzero = grouped.assign(kondisi=np.where(grouped.y.to_numpy()==0,"minggu_nol","minggu_positif")).groupby(
    ["model","fitur","periode","kondisi"]).apply(metrik_grup,include_groups=False).reset_index()
byclass.to_csv("metrik_per_kelas_run_terbaru.csv",index=False)
byzero.to_csv("metrik_minggu_nol_positif_run_terbaru.csv",index=False)
print("KELAS (hasil input saat ini):")
print(byclass[byclass.periode=="test"].round(6).to_string(index=False))

print(result.to_string(index=False))
result.to_csv("metrik_colab_terbaru_rekalkulasi.csv", index=False)

rows = []
for model in sorted(grouped["model"].unique()):
    valid = df[(df.model==model)&(df.periode=="validation")&(df.fitur.astype(str).str.contains("B1"))]
    test = df[(df.model==model)&(df.periode=="test")&(df.fitur.astype(str).str.contains("B1"))]
    if valid.empty or test.empty:
        continue
    candidates = []
    for threshold in np.round(np.arange(0,5.01,0.05),2):
        score = f1_score(valid.y > 0, valid.y_pred >= threshold, zero_division=0)
        candidates.append((score, -threshold, threshold))
    # np.argmax in original modeling notebook chooses FIRST maximum => smallest threshold in tie
    threshold = float(np.round(np.arange(0,5.01,0.05),2)[int(np.argmax([x[0] for x in candidates]))])
    actual = test.y > 0
    predicted = test.y_pred >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
    rows.append(dict(model=model, threshold_unit=threshold,
                     precision=precision_score(actual,predicted,zero_division=0),
                     recall=recall_score(actual,predicted,zero_division=0),
                     f1=f1_score(actual,predicted,zero_division=0),
                     TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
extra = pd.DataFrame(rows)
extra.to_csv("f1_colab_terbaru_rekalkulasi.csv", index=False)
print(extra.to_string(index=False))

print("Sumber angka: hanya file prediksi input yang diberikan. Jangan campur dengan arsip run sebelumnya.")
