"""Siapkan dataset satu putaran ke dataset/<nama>/.

Sumbernya salah satu dari:
- folder putaran di repo api, mis. `chatbot/api/eval/laya/data/r4`, yang berisi
  kaggle.zip dan hasil pembanding `hasil_<model>_<set>[_<ket>].jsonl`;
- kaggle.zip saja (dibuat `bangun_dataset.py` di api).

Isi kaggle.zip (latih_laya.py, evaluasi.py, train, val, uji, kalibrasi, manifest)
diekstrak apa adanya, sama dengan input notebook Kaggle. Dengan begitu kode latihnya
sama persis dengan yang dipakai di Kaggle untuk dataset itu. Hash data diperiksa
terhadap manifest.

Bila sumbernya folder putaran, file hasil pembanding ikut disalin ke
dataset/<nama>/banding/<model>[-<ket>]/hasil_<set>.jsonl untuk keputusan.py.
Contoh r4: hasil_r1_uji.jsonl -> banding/r1/hasil_uji.jsonl, dan
hasil_r4_kalibrasi_kaggle.jsonl -> banding/r4-kaggle/hasil_kalibrasi.jsonl.

    uv run siapkan.py C:/Users/YOGA/Documents/chatbot/api/eval/laya/data/r4
    uv run siapkan.py D:/unduhan/kaggle.zip --nama r5
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import zipfile
from pathlib import Path

from umum import DATA, DATASET, SKRIP, cek_dataset

POLA_HASIL = re.compile(r"hasil_(?P<model>.+?)_(?P<set>uji|kalibrasi)(?:_(?P<ket>.+))?\.jsonl")


def ekstrak(zip_path: Path, tujuan: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        nama = set(z.namelist())
        kurang = [n for n in SKRIP + DATA if n not in nama]
        if kurang:
            sys.exit(f"{zip_path} bukan kaggle.zip dari bangun_dataset, kurang: {kurang}")
        # Hanya file yang dikenal, tanpa folder: isi zip tidak bisa menulis di luar tujuan.
        for n in SKRIP + DATA:
            (tujuan / n).write_bytes(z.read(n))


def cek_hash(folder: Path, manifest: dict) -> None:
    for nama, harap in manifest.get("sha256", {}).items():
        nyata = hashlib.sha256((folder / nama).read_bytes()).hexdigest()
        if nyata != harap:
            sys.exit(f"hash {nama} tidak cocok dengan manifest: {nyata[:16]} != {harap[:16]}")


def salin_banding(sumber: Path, tujuan: Path) -> list[str]:
    salin = []
    for f in sorted(sumber.glob("hasil_*.jsonl")):
        m = POLA_HASIL.fullmatch(f.name)
        if not m:
            continue
        nama = m["model"] + (f"-{m['ket']}" if m["ket"] else "")
        d = tujuan / "banding" / nama
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, d / f"hasil_{m['set']}.jsonl")
        log = f.with_suffix(".log")
        if log.exists():
            shutil.copyfile(log, d / f"hasil_{m['set']}.log")
        salin.append(f"{nama}/{m['set']}")
    return salin


def main() -> None:
    ap = argparse.ArgumentParser(description="Siapkan dataset putaran dari api/ ke dataset/")
    ap.add_argument("sumber", type=Path, help="folder putaran di api, atau kaggle.zip")
    ap.add_argument("--nama", help="nama dataset; bawaan: nama folder putaran")
    ap.add_argument("--timpa", action="store_true", help="hapus dataset/<nama> yang sudah ada")
    a = ap.parse_args()

    sumber = a.sumber.resolve()
    if sumber.is_dir():
        zip_path = sumber / "kaggle.zip"
        if not zip_path.is_file():
            sys.exit(f"{sumber} tidak berisi kaggle.zip")
        nama = a.nama or sumber.name
    elif sumber.suffix == ".zip" and sumber.is_file():
        zip_path = sumber
        if not a.nama:
            sys.exit("sumber berupa zip: isi --nama, mis. --nama r5")
        nama = a.nama
    else:
        sys.exit(f"{sumber} bukan folder putaran atau file .zip")

    tujuan = DATASET / nama
    if tujuan.exists():
        if not a.timpa:
            sys.exit(f"{tujuan} sudah ada; pakai --timpa untuk menggantinya")
        shutil.rmtree(tujuan)
    tujuan.mkdir(parents=True)

    ekstrak(zip_path, tujuan)
    manifest = cek_dataset(tujuan)
    cek_hash(tujuan, manifest)
    banding = salin_banding(sumber, tujuan) if sumber.is_dir() else []

    j = manifest.get("jumlah", {})
    print(f"dataset {nama} -> {tujuan}")
    print(f"  dibuat      {manifest.get('dibuat')}")
    print(f"  gerbang     {manifest.get('gerbang_sha256', '')[:16]}")
    print(f"  train sha   {manifest.get('sha256', {}).get('train.jsonl', '')[:16]}")
    print(
        f"  jumlah      train {j.get('train')}, val {j.get('val')}, "
        f"uji {j.get('uji')}, kalibrasi {j.get('kalibrasi')}"
    )
    print(f"  per label   {manifest.get('train_per_label')}")
    print(f"  pembanding  {', '.join(banding) if banding else '-'}")


if __name__ == "__main__":
    main()
