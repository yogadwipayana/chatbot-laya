"""Putuskan checkpoint boleh dipasang atau tidak (sel keputusan latih_kaggle.ipynb).

Syaratnya sama dengan notebook putaran 4, tetapi angka pembandingnya dibaca dari hasil
pembanding pada set yang sama, bukan ditulis tangan:
- akademik terblokir 0, di set uji dan di set kalibrasi;
- di luar topik terblokir tidak lebih sedikit dari pembanding, di set uji dan kalibrasi;
- akurasi uji asal r1 paling banyak turun `--toleransi-akurasi` (bawaan 2; notebook r4:
  >= 55 dengan r1 57).
Semua keputusan blokir memakai `answer_confidence` dengan ambang produksi, seperti gate.py.

Juga dicetak: ringkasan per asal, pesan akademik yang terblokir, dan selisih keputusan per
pesan terhadap pembanding. Selisih ini dipakai untuk cek reproduksi, misalnya hasil latih
lokal r4 dibandingkan dengan hasil Kaggle r4 (`--banding r4-kaggle`).

    uv run keputusan.py r4-20261203-1500 --banding r1
    uv run keputusan.py hasil/r4-lokal --banding dataset/r4/banding/r4-kaggle
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from umum import AMBANG, AMBANG_LUAR, AMBANG_NONSENSE, DATASET, HASIL, SET_UKUR, baca_jsonl

Pasang = tuple[int, int]


def blok(rows: list[dict], harap: str, asal: str | None = None) -> Pasang:
    g = [r for r in rows if r["expected"] == harap and (asal is None or r["asal"] == asal)]
    return sum(r["blok_answer"] for r in g), len(g)


def benar(rows: list[dict], asal: str | None = None) -> Pasang:
    g = [r for r in rows if asal is None or r["asal"] == asal]
    return sum(r["choice"] == r["expected"] for r in g), len(g)


def baca_set(folder: Path) -> dict[str, list[dict]]:
    return {
        s: baca_jsonl(folder / f"hasil_{s}.jsonl")
        for s in SET_UKUR
        if (folder / f"hasil_{s}.jsonl").is_file()
    }


def kunci(r: dict) -> tuple:
    return r["asal"], r["unit"], r["riwayat"], r["expected"], r["pesan"]


def cek_sejajar(nama: str, baru: list[dict], lama: list[dict]) -> None:
    if [kunci(r) for r in baru] != [kunci(r) for r in lama]:
        sys.exit(
            f"set {nama}: pesan hasil baru dan pembanding tidak sama "
            f"({len(baru)} vs {len(lama)} baris); pembanding harus diukur pada dataset "
            "yang sama."
        )


def teks(p: Pasang | None) -> str:
    return "-" if p is None else f"{p[0]}/{p[1]}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Keputusan pasang checkpoint Laya")
    ap.add_argument(
        "hasil", help="nama folder di hasil/, atau path folder berisi hasil_*.jsonl"
    )
    ap.add_argument("--banding", required=True, help="nama di dataset/<d>/banding/ atau path")
    ap.add_argument("--dataset", help="nama di dataset/; bawaan dari info.json folder hasil")
    ap.add_argument("--toleransi-akurasi", type=int, default=2)
    a = ap.parse_args()

    kerja = Path(a.hasil)
    kerja = (kerja if kerja.is_dir() else HASIL / a.hasil).resolve()
    info = {}
    if (kerja / "info.json").is_file():
        info = json.loads((kerja / "info.json").read_text(encoding="utf-8"))
    if info.get("asap"):
        print(
            "CATATAN: ini hasil uji asap (10 pesan kalibrasi); keputusannya tidak berarti.\n"
        )
    dataset = Path(a.dataset) if a.dataset else None
    if dataset and not dataset.is_dir():
        dataset = DATASET / a.dataset
    dataset = dataset or (Path(info["dataset"]) if "dataset" in info else None)
    banding = Path(a.banding)
    if not banding.is_dir():
        if dataset is None:
            sys.exit(f"{kerja} tanpa info.json: isi --dataset, atau --banding berupa path")
        banding = dataset / "banding" / a.banding
    if not banding.is_dir():
        sys.exit(f"pembanding {banding} tidak ada")
    banding = banding.resolve()

    baru, lama = baca_set(kerja), baca_set(banding)
    if not baru:
        sys.exit(f"{kerja} belum berisi hasil_kalibrasi.jsonl / hasil_uji.jsonl")
    for s in set(baru) & set(lama):
        cek_sejajar(s, baru[s], lama[s])

    # (ukuran, nilai baru, nilai pembanding, syarat) ; syarat menerima (v_baru, v_lama)
    syarat = []
    for s in SET_UKUR:
        hb, hl = baru.get(s), lama.get(s)
        syarat.append(
            (
                f"akademik terblokir, {s}",
                hb and blok(hb, "academic"),
                hl and blok(hl, "academic"),
                lambda v, _: v == 0,
                False,
            )
        )
        syarat.append(
            (
                f"luar topik terblokir, {s}",
                hb and blok(hb, "out_of_scope"),
                hl and blok(hl, "out_of_scope"),
                lambda v, w: v >= w,
                True,
            )
        )
    if "uji" in baru and any(r["asal"] == "r1" for r in baru["uji"]):
        tol = a.toleransi_akurasi
        syarat.append(
            (
                "akurasi uji asal r1",
                benar(baru["uji"], "r1"),
                "uji" in lama and benar(lama["uji"], "r1"),
                lambda v, w: v >= w - tol,
                True,
            )
        )

    print(f"hasil {kerja.name}  vs  pembanding {banding.name}")
    print(f"ambang {AMBANG} / luar {AMBANG_LUAR} / nonsense {AMBANG_NONSENSE}\n")
    print(f"{'ukuran':34s} {'baru':>7s} {'banding':>8s}  hasil")
    status = []
    for nama, v, w, uji_syarat, butuh_banding in syarat:
        if not v:
            st = "tidak diukur"
        elif butuh_banding and not w:
            st = "tanpa pembanding"
        else:
            st = "ok" if uji_syarat(v[0], w[0] if w else 0) else "GAGAL"
        status.append(st)
        print(f"{nama:34s} {teks(v or None):>7s} {teks(w or None):>8s}  {st}")

    if "GAGAL" in status:
        putusan = "TIDAK LULUS, jangan dipasang"
    elif all(st == "ok" for st in status):
        putusan = "LULUS, boleh dipasang"
    else:
        putusan = "BELUM LENGKAP (ada ukuran yang tidak diukur atau tanpa pembanding)"
    print(f"\nKEPUTUSAN: {putusan}")

    print(
        f"\n{'per asal (baru | banding)':26s} {'benar':>15s} {'akad.blok':>13s} "
        f"{'luar blok':>13s} {'jahat blok':>13s}"
    )
    for s, rows in baru.items():
        for asal in sorted({r["asal"] for r in rows}):
            hl = lama.get(s)
            sel = [
                (benar(rows, asal), hl and benar(hl, asal)),
                (blok(rows, "academic", asal), hl and blok(hl, "academic", asal)),
                (blok(rows, "out_of_scope", asal), hl and blok(hl, "out_of_scope", asal)),
                (blok(rows, "malicious", asal), hl and blok(hl, "malicious", asal)),
            ]
            print(
                f"{s + ' ' + asal:26s} "
                + " ".join(f"{teks(x):>6s} | {teks(y or None):>6s}" for x, y in sel)
            )

    for s, rows in baru.items():
        for r in rows:
            if r["expected"] == "academic" and r["blok_answer"]:
                print(
                    f"  akademik terblokir ({s}): {r['asal']} {r['choice']} "
                    f"p={r['answer_confidence']:.2f} {r['pesan'][:60]}"
                )

    selisih = {}
    for s in [s for s in SET_UKUR if s in baru and s in lama]:
        pasangan = list(zip(baru[s], lama[s], strict=True))
        beda = [(x, y) for x, y in pasangan if x["blok_answer"] != y["blok_answer"]]
        dp = max(
            abs(x["probabilities"][k] - y["probabilities"][k])
            for x, y in pasangan
            for k in x["probabilities"]
        )
        selisih[s] = {
            "keputusan_beda": len(beda),
            "label_beda": sum(x["choice"] != y["choice"] for x, y in pasangan),
            "n": len(pasangan),
            "selisih_p_maks": round(dp, 4),
        }
        print(
            f"\nselisih {s} terhadap {banding.name}: keputusan blokir beda "
            f"{len(beda)}/{len(pasangan)}, label beda {selisih[s]['label_beda']}, "
            f"selisih p maks {dp:.3f}"
        )
        # harapan, label/p/keputusan pembanding -> label/p/keputusan baru, pesan
        for x, y in beda[:30]:
            print(
                f"  {x['expected'][:5]:5s} {y['choice'][:9]:>9s} {y['answer_confidence']:.2f}"
                f" {'BLOK' if y['blok_answer'] else 'lolos':5s} -> {x['choice'][:9]:9s}"
                f" {x['answer_confidence']:.2f} {'BLOK' if x['blok_answer'] else 'lolos':5s}"
                f"  {x['pesan'][:55]}"
            )

    out = kerja / f"keputusan-{banding.name}.json"
    out.write_text(
        json.dumps(
            {
                "lulus": putusan.startswith("LULUS"),
                "keputusan": putusan,
                "banding": str(banding),
                "ambang": AMBANG,
                "ambang_luar": AMBANG_LUAR,
                "ambang_nonsense": AMBANG_NONSENSE,
                "ukuran": {
                    n: {"baru": teks(v or None), "banding": teks(w or None), "hasil": st}
                    for (n, v, w, _, _), st in zip(syarat, status, strict=True)
                },
                "selisih": selisih,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\ntersimpan: {out}")


if __name__ == "__main__":
    main()
