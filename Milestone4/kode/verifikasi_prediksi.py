"""Hitung ulang metrik regresi dari CSV prediksi hasil eksekusi yang tersedia."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score

root = Path(__file__).resolve().parents[1]
file = root / "artifacts" / "prediksi_seluruh_varian.csv.gz"
if not file.is_file():
    raise SystemExit(f"Belum ada prediksi: {file}. Jalankan notebook model terlebih dahulu.")

df = pd.read_csv(file)
required = {"model", "fitur", "periode", "y", "y_pred"}
if not required.issubset(df.columns):
    raise ValueError(f"Kolom tidak lengkap: {required - set(df.columns)}")

records = []
for (model, fitur, periode), g in df.groupby(["model", "fitur", "periode"], sort=True):
    a = g["y"].to_numpy(dtype=float)
    p = g["y_pred"].to_numpy(dtype=float)
    error = a - p
    records.append({
        "model": model, "fitur": fitur, "periode": periode,
        "n": len(g),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.square(error).mean())),
        "WAPE_persen": float(100 * np.abs(error).sum() / a.sum()) if a.sum() > 0 else np.nan,
        "R2": float(r2_score(a, p)) if len(a) > 1 else np.nan,
    })

result = pd.DataFrame(records)
dest = root / "artifacts" / "metrik_dihitung_ulang.csv"
result.to_csv(dest, index=False)
print(result.round(6).to_string(index=False))
print("\nTersimpan:", dest)
