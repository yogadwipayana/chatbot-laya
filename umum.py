"""Bagian bersama latih.py, ukur.py, dan keputusan.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent
DATASET = AKAR / "dataset"
HASIL = AKAR / "hasil"

# Ambang produksi (`gate.GatePolicy`, server sejak 2026-11-20), sama dengan notebook Kaggle.
AMBANG = 0.7  # smalltalk, malicious (LAYA_BLOCK_THRESHOLD)
AMBANG_LUAR = 0.7  # out_of_scope (LAYA_OUT_OF_SCOPE_THRESHOLD)
AMBANG_NONSENSE = 0.95  # nonsense (LAYA_NONSENSE_THRESHOLD)

SKRIP = ("latih_laya.py", "evaluasi.py")
DATA = ("train.jsonl", "val.jsonl", "uji.jsonl", "kalibrasi.jsonl", "manifest.json")
SET_UKUR = ("kalibrasi", "uji")


def baca_jsonl(path: Path) -> list[dict]:
    return [json.loads(b) for b in path.read_text(encoding="utf-8").splitlines() if b.strip()]


def tulis_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def cek_dataset(folder: Path) -> dict:
    """Pastikan folder berisi skrip dan data dari kaggle.zip; kembalikan manifest."""
    if not folder.is_dir():
        sys.exit(f"dataset {folder} tidak ada; jalankan siapkan.py dulu")
    kurang = [n for n in SKRIP + DATA if not (folder / n).is_file()]
    if kurang:
        sys.exit(f"dataset {folder} tidak lengkap, kurang: {', '.join(kurang)}")
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def env_anak() -> dict[str, str]:
    """Lingkungan proses anak: UTF-8 di konsol Windows (skrip mencetak teks Indonesia
    dan membaca JSON tanpa encoding eksplisit), tanpa peringatan symlink cache HF."""
    env = dict(os.environ)
    env.update(
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONUNBUFFERED="1",
        HF_HUB_DISABLE_SYMLINKS_WARNING="1",
    )
    return env


def jalankan(cmd: list[str], log: Path, cwd: Path) -> None:
    """Jalankan perintah, tampilkan keluarannya, dan salin ke `log`. Berhenti bila gagal."""
    print(f"\n$ {' '.join(cmd)}\n", flush=True)
    with (
        log.open("w", encoding="utf-8") as f,
        subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env_anak(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as p,
    ):
        assert p.stdout is not None
        for baris in p.stdout:
            sys.stdout.write(baris)
            sys.stdout.flush()
            f.write(baris)
        p.wait()
    if p.returncode:
        sys.exit(f"gagal (kode {p.returncode}); log lengkap di {log}")


def ukur(
    dataset: Path,
    model: str,
    keluar: Path,
    sets: list[str],
    device: str,
    batas: int | None = None,
) -> None:
    """Jalankan evaluasi.py milik dataset pada set kalibrasi dan/atau uji.

    Keluaran per set: hasil_<set>.jsonl (per pesan) dan hasil_<set>.log (ringkasan).
    Urutan pesan di hasil sama dengan urutan di dataset, sehingga keputusan.py bisa
    membandingkan dua hasil baris demi baris.
    """
    keluar.mkdir(parents=True, exist_ok=True)
    for nama in sets:
        sumber = dataset / f"{nama}.jsonl"
        if batas:
            sumber = keluar / f"{nama}_asap.jsonl"
            tulis_jsonl(sumber, baca_jsonl(dataset / f"{nama}.jsonl")[:batas])
        jalankan(
            [
                sys.executable,
                str(dataset / "evaluasi.py"),
                "--uji",
                str(sumber),
                "--model",
                model,
                "--device",
                device,
                "--ambang",
                str(AMBANG),
                "--ambang-luar",
                str(AMBANG_LUAR),
                "--ambang-nonsense",
                str(AMBANG_NONSENSE),
                "--out",
                str(keluar / f"hasil_{nama}.jsonl"),
            ],
            keluar / f"hasil_{nama}.log",
            cwd=keluar,
        )
