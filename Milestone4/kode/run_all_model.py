"""Jalankan ulang notebook pemodelan dari awal dengan data lokal. Tidak mengubah hyperparameter."""
from pathlib import Path
from nbclient import NotebookClient
import nbformat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "HASIL_EDA_M5_SHOS.zip"
SOURCE = ROOT / "notebooks" / "02_Pemodelan_12_Tahap_RunAll_Bukti.ipynb"
OUTPUT = ROOT / "notebooks" / "02_RunAll_Mahasiswa.ipynb"

if not DATA.is_file():
    raise SystemExit(
        f"Input tidak ditemukan: {DATA}. "
        "Salin ZIP hasil EDA ke folder data/ sebelum menjalankan."
    )

notebook = nbformat.read(SOURCE, as_version=4)
client = NotebookClient(
    notebook,
    timeout=1800,
    kernel_name="python3",
    allow_errors=False,
    resources={"metadata": {"path": str(ROOT / "notebooks")}},
)
client.execute()
nbformat.write(notebook, OUTPUT)
prediksi = ROOT / "artifacts" / "prediksi_seluruh_varian.csv.gz"
if not prediksi.is_file():
    raise SystemExit("Eksekusi berakhir tetapi CSV prediksi tidak ditemukan.")

print("RUN ALL SELESAI. Notebook hasil eksekusi:", OUTPUT)
print("File prediksi:", prediksi)
print("Periksa semua output dan bandingkan dengan laporan sebelum pengumpulan.")
