# Latih Laya di GPU lokal

Melatih checkpoint Laya untuk gerbang PANDU di PC sendiri (RTX 4060, 8 GB). Proyek ini
menggantikan notebook Kaggle `chatbot/api/eval/laya/latih_kaggle.ipynb`: langkahnya sama
(latih → ukur kalibrasi → ukur uji sekali → keputusan → `laya-pandu-gerbang.tgz`), tetapi
jalan di Windows tanpa batas kuota GPU Kaggle.

Pembuatan dataset **tetap di repo api**, karena butuh database dan LLM gateway:

```
chatbot/api (laptop)                                   repo ini (PC RTX 4060)
buat_pesan → label_jev → bangun_dataset → kaggle.zip ──> siapkan → latih → keputusan ──> server /laya
```

Latar belakang, hasil tiap putaran, dan syarat lulus ada di `chatbot/api/docs/laya.md`.
Cara memasang checkpoint di server dan rollback ada di `chatbot/api/docs/kaggle.md` §9–§12.

| File | Isi |
|---|---|
| `cek_gpu.py` | Cek torch CUDA, driver, VRAM kosong, uji fp16 |
| `siapkan.py` | Ekstrak `kaggle.zip` satu putaran ke `dataset/<nama>/`, cek hash, salin hasil pembanding |
| `latih.py` | Latih (`latih_laya.py` dari dataset), ukur, bungkus `.tgz`; catat VRAM puncak |
| `ukur.py` | Ukur checkpoint lain (mis. yang sedang di produksi) sebagai pembanding |
| `keputusan.py` | Sel keputusan notebook: lulus/tidak terhadap pembanding, plus selisih per pesan |
| `umum.py` | Ambang produksi dan fungsi bersama |

`latih_laya.py` dan `evaluasi.py` sengaja **tidak** ada di repo ini. Keduanya ikut di
`kaggle.zip` dan diekstrak ke `dataset/<nama>/`, sehingga kode latih tiap putaran sama
persis dengan yang dipakai Kaggle untuk dataset itu. Untuk mengubah cara latih, ubah di
`chatbot/api/eval/laya/` lalu bangun ulang dataset.

Folder yang tidak masuk git:
- `dataset/`: set uji memuat pertanyaan mahasiswa sungguhan.
- `hasil/`: satu folder per run.
- `model/`: checkpoint pembanding. `model/laya-pandu-gerbang-r4/` adalah checkpoint r4 yang
  sedang dipakai produksi. Isinya diekstrak dari `~/laya-pandu-gerbang-r4.tgz` di server,
  sha256 `0839528c…`.

## 1. Persiapan PC (sekali)

1. **Driver NVIDIA** versi R560 ke atas. Cek di PowerShell: `nvidia-smi`. Kolom
   *CUDA Version* harus ≥ 12.6, karena torch di sini memakai build `cu126`.
2. **git** dan **uv**:
   ```powershell
   winget install Git.Git
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   uv mengunduh Python 3.12 sendiri, jadi Python tidak perlu dipasang terpisah.
3. **Pindahkan proyek ke PC.** Cara paling mudah: salin seluruh folder `laya` dari laptop,
   **termasuk** `dataset/` dan `model/`. Lewat flashdisk atau folder bersama, ±660 MB. Kalau
   memakai git clone, salin `dataset/` dan `model/` secara terpisah.
4. **Pasang dependensi**, dari folder proyek:
   ```powershell
   uv sync          # unduh torch CUDA ±2,6 GB, sekali saja
   uv run cek_gpu.py
   ```
   `cek_gpu.py` harus diakhiri `SIAP`.

## 2. Dataset

```powershell
uv run siapkan.py C:\...\chatbot\api\eval\laya\data\r4     # folder putaran di repo api
uv run siapkan.py D:\kaggle-r5.zip --nama r5               # atau zip saja
```

- Dari folder putaran, file `hasil_<model>_<set>[_<ket>].jsonl` ikut disalin sebagai
  pembanding.
- r4 sudah disiapkan di laptop: `dataset/r4/` berisi data dan pembanding `r1`,
  `r4-kaggle`, `r4-server`, dan `r4-laptop-cpu` (hasil pemeriksaan 3b di laptop).

## 3. Pertama kali di PC: tiga pemeriksaan

Ketiganya memakai dataset r4 yang hasilnya sudah diketahui, jadi masalah di PC atau di
lingkungan baru kelihatan sebelum dipakai untuk putaran baru.

**a. Uji asap (beberapa menit).** 32 baris latih terpanjang, 1 epoch, 10 pesan
kalibrasi:

```powershell
uv run latih.py --dataset r4 --asap
```

- Model dasar (±680 MB) diunduh dari Hugging Face pada saat pertama. Di jaringan lambat,
  langkah ini yang paling lama.
- Di akhir tercetak `VRAM puncak X GiB dari 8.0 GiB`. Karena memakai baris terpanjang,
  angka ini mendekati puncak latih penuh. Kalau mendekati atau melebihi 8, lihat
  *VRAM 8 GB* di bawah.

**b. Kesetaraan lingkungan dengan server.** Ukur checkpoint r4 produksi di GPU PC, lalu
bandingkan dengan hasil server:

```powershell
uv run ukur.py --dataset r4 --model model\laya-pandu-gerbang-r4 --nama r4-pc --tanpa-uji
uv run keputusan.py dataset\r4\banding\r4-pc --dataset r4 --banding r4-server
```

- Harapannya `keputusan blokir beda 0/83`.
- Di CPU laptop hasilnya 0/83 keputusan beda, 0 label beda, selisih p maks 0,0001
  (`dataset/r4/banding/r4-laptop-cpu`). Di GPU selisih p kecil masih wajar.
- Kalau ada keputusan yang berbeda, berarti torch atau CUDA di PC menghasilkan angka yang
  berbeda dari server. Jangan lanjut melatih sebelum itu diperiksa.

**c. Reproduksi r4.** Latih ulang r4 di PC, lalu bandingkan dengan hasil Kaggle r4:

```powershell
uv run latih.py --dataset r4 --nama r4-pc --tanpa-uji
uv run keputusan.py r4-pc --banding r4-kaggle    # selisih terhadap Kaggle
uv run keputusan.py r4-pc --banding r1           # syarat seperti notebook
```

- GPU dan versi pustaka berbeda dari Kaggle, jadi hasilnya tidak akan identik bit per bit.
  Yang diharapkan:
  - `hasil\r4-pc\laya-pandu-gerbang\laporan_latih.json` mendekati laporan Kaggle r4
    (`model\laya-pandu-gerbang-r4\laporan_latih.json`): validasi 96,1%, CE 0,248,
    temperature `choice` 1,081, epoch terbaik 4, 9,3 menit di T4.
  - Hanya sedikit keputusan kalibrasi yang berbeda.
  - Hasil terhadap r1 sama dengan Kaggle: luar topik kalibrasi ±15/24, jadi TIDAK LULUS.
- Angka "akademik_terblokir" di log per epoch memakai ambang lama di `latih_laya.py`
  (luar topik 0,9), jadi bisa lebih rendah dari keadaan produksi. Pemilihan bobot tidak
  terpengaruh karena memakai CE. Keputusan juga tidak, karena dihitung dari hasil ukur
  dengan ambang produksi.
- `--tanpa-uji` dipakai supaya set uji tidak dilihat lagi untuk run yang hanya berfungsi
  sebagai pemeriksaan.

## 4. Putaran baru (mis. r5)

1. Di laptop, di repo api: buat data dan bangun dataset seperti putaran 3/4
   (`chatbot/api/eval/laya/README.md`). Hasilnya `api/eval/laya/data/r5/kaggle.zip`.
2. Pindahkan folder `r5` itu (atau `kaggle.zip`-nya) ke PC, lalu
   `uv run siapkan.py <folder-r5>`.
3. Ukur checkpoint produksi (r4) pada set r5 sebagai pembanding:
   ```powershell
   uv run ukur.py --dataset r5 --model model\laya-pandu-gerbang-r4 --nama r4
   ```
4. Latih dan ukur. Set uji diukur sekali, di akhir run ini:
   ```powershell
   uv run latih.py --dataset r5 --nama r5
   uv run keputusan.py r5 --banding r4
   ```
5. Hanya bila `LULUS`, pasang `hasil\r5\laya-pandu-gerbang.tgz` di server mengikuti
   `docs/kaggle.md` §9, lalu jalankan cek kesesuaian §10 (bandingkan dengan
   `hasil\r5\hasil_kalibrasi.jsonl`). Formatnya sama dengan Output Kaggle.
6. Catat hasilnya di `chatbot/api/docs/laya.md`: `info.json` (versi, GPU, VRAM, menit),
   `laya-pandu-gerbang\laporan_latih.json`, dan `keputusan-r4.json`.

Pilihan latih: `--epochs`, `--micro-batch`, `--grad-accum`, `--seed`. Argumen lain
`latih_laya.py` ditaruh setelah `--`, misalnya `uv run latih.py --dataset r5 -- --lr-head 2e-4`.
Untuk memilih di antara beberapa run, bandingkan **set kalibrasi** saja (`--tanpa-uji`),
lalu ukur set uji sekali pada run yang dipilih:

```powershell
uv run ukur.py --dataset r5 --model hasil\r5-e6\laya-pandu-gerbang --nama r5-e6
```

## VRAM 8 GB

- **Perkiraan kebutuhan.** Latih penuh memakai bobot, gradien, dan state AdamW dalam fp32
  untuk ±322 juta parameter, yaitu ±5,2 GiB, ditambah aktivasi dan konteks CUDA.
  Perkiraannya 6–7 GiB untuk batch 16. Angka sebenarnya ada di `info.json` → `vram`
  setelah uji asap.
- **Kalau VRAM kurang**, pakai batch efektif yang sama dengan potongan lebih kecil:
  `--micro-batch 8 --grad-accum 2`. Hasilnya tidak identik dengan batch 16, karena
  normalisasi advantage RLCD dihitung per potongan, tetapi learning rate dan jumlah update
  sama.
- **Lambat tanpa galat.** Driver Windows bisa memindahkan memori GPU yang penuh ke RAM
  sistem (*CUDA Sysmem Fallback*), sehingga latih menjadi berkali-kali lebih lambat tanpa
  galat OOM. Tanda-tandanya:
  - `latih.py` mencetak PERINGATAN melebihi VRAM fisik;
  - satu epoch jauh lebih lama dari Kaggle (±2,3 menit per epoch di T4; RTX 4060
    seharusnya tidak lebih lambat).

  Untuk mematikannya: NVIDIA Control Panel → *Manage 3D Settings* → *Program Settings* →
  tambahkan `python.exe` dari `.venv\Scripts` → *CUDA - Sysmem Fallback Policy* →
  **Prefer No Sysmem Fallback**. Setelah itu kekurangan VRAM muncul sebagai galat OOM.
- **Kosongkan GPU.** Tutup browser, game, dan aplikasi lain yang memakai GPU. Kalau CPU
  punya grafis terpadu, monitor bisa dicolokkan ke motherboard supaya VRAM 4060 utuh untuk
  latih.

## Beda dengan Kaggle

| | Kaggle (r1–r4) | PC ini |
|---|---|---|
| GPU | T4 16 GB | RTX 4060 8 GB |
| Kode latih/ukur | `latih_laya.py`, `evaluasi.py` dari dataset | sama |
| Presisi, seed, hiperparameter | AMP fp16, seed 20260930, 4 epoch, batch 16 | sama (bawaan) |
| Pustaka | torch bawaan image Kaggle, transformers 5.20.2 (tercatat di checkpoint r4), laya v0.3.22 | `uv.lock`: torch 2.14.1+cu126, transformers 5.25.1, laya v0.3.22 |
| Ambang ukur | 0,7 / luar 0,7 / nonsense 0,95 | sama (`umum.py`) |

Karena pustaka dan GPU berbeda, pemeriksaan 3b dan 3c perlu dijalankan sekali sebelum
hasil PC dipakai untuk skripsi.

**Sudah diperiksa di laptop (2026-12-03, CPU, versi persis `uv.lock` kecuali torch build
CPU):**
- `siapkan.py` r4: hash cocok dengan manifest.
- `keputusan.py` atas hasil Kaggle r4 terhadap r1 menghasilkan angka dan keputusan yang
  sama dengan sel keputusan notebook (TIDAK LULUS, luar topik kalibrasi 15/24 < 18).
- Inferensi checkpoint r4 sama dengan server: 0/83 keputusan beda, selisih p maks 0,0001.
- Jalur latih `latih_laya.py` berjalan sampai selesai: encoder penuh, gradient
  checkpointing, kalibrasi temperature, dan simpan. Ujinya memakai 32 baris terpanjang
  (380 token).
- Checkpoint hasilnya bisa dimuat `laya.load`. Format `encoder/config.json` dan
  `tokenizer_config.json` sama dengan checkpoint Kaggle yang sudah berjalan di server;
  bedanya hanya `transformers_version`.

**Belum diperiksa:** CUDA, AMP fp16, dan VRAM 8 GB, karena laptop tidak punya GPU NVIDIA.
Pengunduhan model dasar juga belum, karena jaringan laptop terlalu lambat. Uji asap
(langkah 3a) di PC mencakup keduanya.

## Masalah umum

- **`CUDA tidak tersedia`**: jalankan `uv run cek_gpu.py`. Biasanya penyebabnya driver
  lama (*CUDA Version* < 12.6), atau `uv sync` belum dijalankan.
- **`dataset ... tidak lengkap`**: zip bukan buatan `bangun_dataset.py`, atau ada file yang
  terhapus. Jalankan ulang `siapkan.py ... --timpa`.
- **`hash ... tidak cocok dengan manifest`**: data rusak saat disalin. Salin ulang.
- **`pesan hasil baru dan pembanding tidak sama`**: pembanding diukur pada dataset lain.
  Ukur ulang dengan `ukur.py --dataset <yang sama>`.
- **Unduhan model dari Hugging Face gagal**: cek internet. Cache ada di
  `%USERPROFILE%\.cache\huggingface` dan hanya diunduh sekali.
