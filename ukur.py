"""Ukur checkpoint lain pada set sebuah dataset, untuk dijadikan pembanding keputusan.py.

Contoh untuk putaran baru: checkpoint yang sedang dipakai produksi (r4) diukur pada set
r5, lalu checkpoint r5 dibandingkan dengannya. Hasil ditulis ke
dataset/<dataset>/banding/<nama>/hasil_<set>.jsonl.

    uv run ukur.py --dataset r5 --model model/laya-pandu-gerbang-r4 --nama r4
    uv run ukur.py --dataset r5 --model basis --nama basis --tanpa-uji    # zero-shot

`--model` adalah folder checkpoint (isi laya-pandu-gerbang.tgz) atau `basis`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from umum import DATASET, cek_dataset, ukur


def main() -> None:
    ap = argparse.ArgumentParser(description="Ukur checkpoint sebagai pembanding")
    ap.add_argument("--dataset", required=True, help="nama di dataset/ (mis. r5) atau path")
    ap.add_argument("--model", required=True, help="folder checkpoint, atau 'basis'")
    ap.add_argument("--nama", required=True, help="nama pembanding, mis. r4")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tanpa-uji", action="store_true", help="ukur set kalibrasi saja")
    ap.add_argument("--timpa", action="store_true")
    a = ap.parse_args()

    dataset = Path(a.dataset)
    dataset = (dataset if dataset.is_dir() else DATASET / a.dataset).resolve()
    cek_dataset(dataset)
    model = a.model
    if model != "basis":
        p = Path(model).resolve()
        if not (p / "rl_agent_config.json").is_file():
            sys.exit(f"{p} bukan folder checkpoint Laya (tidak ada rl_agent_config.json)")
        model = str(p)
    keluar = dataset / "banding" / a.nama
    if keluar.exists() and not a.timpa:
        sys.exit(f"{keluar} sudah ada; pakai --timpa untuk mengukur ulang")
    ukur(
        dataset,
        model,
        keluar,
        ["kalibrasi"] if a.tanpa_uji else ["kalibrasi", "uji"],
        a.device,
    )
    print(f"\nSELESAI -> {keluar}")


if __name__ == "__main__":
    main()
