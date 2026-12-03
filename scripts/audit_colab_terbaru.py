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
cols = {"model", "fitur", "periode", "y", "y_pred"}
assert cols.issubset(df), cols - set(df.columns)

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
print(result.to_string(index=False))
result.to_csv("metrik_colab_terbaru_rekalkulasi.csv", index=False)

rows = []
for model in sorted(df["model"].unique()):
    valid = df[(df.model==model)&(df.periode=="validation")&(df.fitur.astype(str).str.contains("B1"))]
    test = df[(df.model==model)&(df.periode=="test")&(df.fitur.astype(str).str.contains("B1"))]
    if valid.empty or test.empty:
        continue
    candidates = []
    for threshold in np.arange(0,5.0001,0.05):
        score = f1_score(valid.y > 0, valid.y_pred > threshold, zero_division=0)
        candidates.append((score, -threshold, threshold))
    threshold = max(candidates)[2]
    actual = test.y > 0
    predicted = test.y_pred > threshold
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
    rows.append(dict(model=model, threshold_unit=threshold,
                     precision=precision_score(actual,predicted,zero_division=0),
                     recall=recall_score(actual,predicted,zero_division=0),
                     f1=f1_score(actual,predicted,zero_division=0),
                     TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
extra = pd.DataFrame(rows)
extra.to_csv("f1_colab_terbaru_rekalkulasi.csv", index=False)
print(extra.to_string(index=False))
