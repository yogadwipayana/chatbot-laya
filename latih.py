"""Latih checkpoint Laya di GPU lokal lalu ukur, seperti latih_kaggle.ipynb.

Langkahnya sama dengan notebook:
1. `latih_laya.py` dari dataset (kode yang sama dengan Kaggle untuk dataset itu);
2. ukur set kalibrasi, lalu set uji sekali, dengan ambang produksi;
3. bungkus checkpoint menjadi laya-pandu-gerbang.tgz (format Output Kaggle).
Keputusan pasang/tidak dihitung terpisah dengan keputusan.py.

    uv run latih.py --dataset r4 --asap         # uji asap ±2 menit, cek VRAM
    uv run latih.py --dataset r4                # 4 epoch, batch 16 (sama dengan Kaggle)
    uv run latih.py --dataset r4 --micro-batch 8 --grad-accum 2   # bila VRAM kurang
    uv run latih.py --dataset r4 -- --lr-head 2e-4                # argumen lain latih_laya.py

Keluaran di hasil/<nama>/: laya-pandu-gerbang/ (checkpoint + laporan_latih.json),
laya-pandu-gerbang.tgz, log_latih.txt, hasil_<set>.jsonl/.log, info.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tarfile
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from umum import DATASET, HASIL, baca_jsonl, cek_dataset, jalankan, tulis_jsonl, ukur

OUT = "laya-pandu-gerbang"

# Menjalankan latih_laya.py di proses yang sama dengan pencatat VRAM puncak. Dijalankan
# lewat `python -c`, jadi latih_laya.py tetap file asli dari dataset tanpa diubah.
SHIM = """\
import json, runpy, sys, torch
skrip, sys.argv = sys.argv[1], sys.argv[1:]
try:
    runpy.run_path(skrip, run_name="__main__")
finally:
    if torch.cuda.is_available() and torch.cuda.max_memory_reserved():
        gib = 2**30
        info = {
            "gpu": torch.cuda.get_device_name(0),
            "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / gib, 2),
            "vram_puncak_dialokasikan_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
            "vram_puncak_dicadangkan_gib": round(torch.cuda.max_memory_reserved() / gib, 2),
        }
        print("VRAM:", info, flush=True)
        with open("vram.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)
"""


def data_asap(dataset: Path, tujuan: Path) -> Path:
    """32 baris latih terpanjang (aktivasi terbesar, jadi puncak VRAM mendekati latih
    penuh) dan 16 baris validasi. Manifest disalin agar laporan tetap lengkap."""
    tujuan.mkdir(parents=True)
    train = baca_jsonl(dataset / "train.jsonl")
    train.sort(key=lambda r: len(json.dumps(r["state"], ensure_ascii=False)), reverse=True)
    tulis_jsonl(tujuan / "train.jsonl", train[:32])
    tulis_jsonl(tujuan / "val.jsonl", baca_jsonl(dataset / "val.jsonl")[:16])
    (tujuan / "manifest.json").write_bytes((dataset / "manifest.json").read_bytes())
    return tujuan


def main() -> None:
    argv = sys.argv[1:]
    tambahan = argv[argv.index("--") + 1 :] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv

    ap = argparse.ArgumentParser(description="Latih dan ukur Laya di GPU lokal")
    ap.add_argument("--dataset", required=True, help="nama di dataset/ (mis. r4) atau path")
    ap.add_argument("--nama", help="nama folder di hasil/; bawaan <dataset>-<waktu>")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20260930, help="sama dengan Kaggle")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tanpa-uji", action="store_true", help="ukur set kalibrasi saja")
    ap.add_argument(
        "--asap",
        action="store_true",
        help="uji asap: 32 baris terpanjang, 1 epoch, ukur 10 pesan kalibrasi, tanpa tgz",
    )
    a = ap.parse_args(argv)

    dataset = Path(a.dataset)
    dataset = (dataset if dataset.is_dir() else DATASET / a.dataset).resolve()
    manifest = cek_dataset(dataset)

    if a.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            sys.exit(
                "CUDA tidak tersedia. Jalankan `uv run cek_gpu.py` untuk melihat sebabnya, "
                "atau pakai --device cpu (hanya untuk --asap)."
            )

    nama = a.nama or f"{dataset.name}-{'asap-' if a.asap else ''}{datetime.now():%Y%m%d-%H%M}"
    kerja = HASIL / nama
    if kerja.exists():
        sys.exit(f"{kerja} sudah ada; pakai --nama lain")
    kerja.mkdir(parents=True)

    data = data_asap(dataset, kerja / "data_asap") if a.asap else dataset
    epochs = 1 if a.asap else a.epochs
    cmd = [
        sys.executable,
        "-c",
        SHIM,
        str(dataset / "latih_laya.py"),
        "--data",
        str(data),
        "--out",
        OUT,
        "--epochs",
        str(epochs),
        "--micro-batch",
        str(a.micro_batch),
        "--grad-accum",
        str(a.grad_accum),
        "--seed",
        str(a.seed),
        "--device",
        a.device,
    ]
    if a.asap and a.device == "cpu":
        cmd.append("--freeze-encoder")  # CPU: head saja, seperti uji asap di server
    cmd += tambahan

    info = {
        "nama": nama,
        "dataset": str(dataset),
        "gerbang_sha256": manifest.get("gerbang_sha256"),
        "train_sha256": manifest.get("sha256", {}).get("train.jsonl"),
        "asap": a.asap,
        "perintah_latih": cmd[3:],
        "versi": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("torch", "laya", "transformers")},
        },
        "mulai": datetime.now().isoformat(timespec="seconds"),
    }

    def simpan_info() -> None:
        (kerja / "info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    simpan_info()

    t = time.time()
    jalankan(cmd, kerja / "log_latih.txt", cwd=kerja)
    info["menit_latih"] = round((time.time() - t) / 60, 1)
    if (kerja / "vram.json").exists():
        info["vram"] = json.loads((kerja / "vram.json").read_text(encoding="utf-8"))
    simpan_info()

    sets = ["kalibrasi"] if a.tanpa_uji or a.asap else ["kalibrasi", "uji"]
    t = time.time()
    ukur(dataset, OUT, kerja, sets, a.device, batas=10 if a.asap else None)
    info["menit_ukur"] = round((time.time() - t) / 60, 1)

    if not a.asap:
        print(f"\nmembungkus {OUT}.tgz ...", flush=True)
        with tarfile.open(kerja / f"{OUT}.tgz", "w:gz") as tar:
            tar.add(kerja / OUT, arcname=OUT)
    info["selesai"] = datetime.now().isoformat(timespec="seconds")
    simpan_info()

    banding = sorted(p.name for p in (dataset / "banding").glob("*") if p.is_dir())
    print(f"\nSELESAI -> {kerja}")
    if "vram" in info:
        v = info["vram"]
        puncak, total = v["vram_puncak_dicadangkan_gib"], v["vram_total_gib"]
        print(f"VRAM puncak {puncak} GiB dari {total} GiB")
        if puncak > total:
            print(
                "  PERINGATAN: melebihi VRAM fisik, driver memakai RAM sistem (sangat "
                "lambat). Kecilkan --micro-batch (lihat README)."
            )
    if banding and not a.asap:
        print(f"Keputusan: uv run keputusan.py {nama} --banding {banding[0]}")
        print(f"  pembanding tersedia: {', '.join(banding)}")


if __name__ == "__main__":
    main()
