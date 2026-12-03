"""Cek apakah PC siap melatih Laya: torch build CUDA, GPU, VRAM kosong, dan uji fp16.

uv run cek_gpu.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time

import torch

# Perkiraan untuk latih penuh batch 16: bobot + gradien + state AdamW fp32 untuk ±322 juta
# parameter ±5,2 GiB, ditambah aktivasi dan konteks CUDA. Angka sebenarnya dicatat
# latih.py (info.json -> vram) setelah uji asap.
PERLU_GIB = 6.5
GIB = 2**30


def main() -> None:
    py = sys.version.split()[0]
    print(f"python {py}, torch {torch.__version__}, CUDA build {torch.version.cuda}")
    if shutil.which("nvidia-smi"):
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        )
        print(f"nvidia-smi: {q.stdout.strip() or q.stderr.strip()}")
    else:
        print("nvidia-smi tidak ditemukan: driver NVIDIA belum terpasang?")

    if torch.version.cuda is None:
        sys.exit(
            "GAGAL: torch yang terpasang build CPU. Jalankan `uv sync` di folder proyek ini."
        )
    if not torch.cuda.is_available():
        sys.exit(
            "GAGAL: torch build CUDA tetapi GPU tidak terdeteksi. Perbarui driver NVIDIA "
            f"(build ini butuh driver yang mendukung CUDA {torch.version.cuda}, "
            "lihat 'CUDA Version' di nvidia-smi)."
        )

    p = torch.cuda.get_device_properties(0)
    bebas, total = torch.cuda.mem_get_info(0)
    print(
        f"GPU: {p.name}, compute {p.major}.{p.minor}, VRAM {total / GIB:.1f} GiB, "
        f"kosong {bebas / GIB:.1f} GiB, bf16 {torch.cuda.is_bf16_supported()}"
    )

    a = torch.randn(4096, 4096, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            (a @ a).sum()
        torch.cuda.synchronize()
    tflops = 20 * 2 * 4096**3 / (time.perf_counter() - t) / 1e12
    print(f"uji matmul fp16: {tflops:.1f} TFLOPS")

    if bebas / GIB < PERLU_GIB:
        print(
            f"\nPERINGATAN: VRAM kosong {bebas / GIB:.1f} GiB < perkiraan {PERLU_GIB} GiB "
            "untuk batch 16. Tutup aplikasi yang memakai GPU (browser, game, Discord), atau "
            "latih dengan --micro-batch 8 --grad-accum 2."
        )
    print("\nSIAP. Langkah berikutnya: uv run latih.py --dataset <nama> --asap")


if __name__ == "__main__":
    main()
