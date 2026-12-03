## Proyek

Runner lokal untuk fine-tuning Laya (gerbang PANDU) di GPU PC sendiri, pengganti
notebook Kaggle `chatbot/api/eval/laya/latih_kaggle.ipynb`. Pembuatan dataset tetap di
repo api (`buat_pesan` → `label_jev` → `bangun_dataset` → `kaggle.zip`); repo ini hanya
menerima dataset itu, melatih, mengukur, dan memutuskan. Panduan lengkap di `README.md`.

- `latih_laya.py` dan `evaluasi.py` **tidak** ada di repo ini: keduanya ikut di
  `kaggle.zip` dan diekstrak ke `dataset/<putaran>/`. Sumber kebenarannya
  `chatbot/api/eval/laya/`. Jangan menyalin atau mengubahnya di sini; ubah di api lalu
  bangun ulang dataset, supaya kode latih tiap putaran tercatat bersama datanya.
- Ambang produksi ada di `umum.py` (`AMBANG`, `AMBANG_LUAR`, `AMBANG_NONSENSE`) dan harus
  sama dengan `gate.GatePolicy` di server.
- Set uji diukur **sekali** per checkpoint. Pemilihan ambang, epoch, atau data memakai set
  kalibrasi, bukan set uji.
- Hasil dan keputusan putaran dicatat di `chatbot/api/docs/laya.md`, bukan di sini.

## Git

- `dataset/`, `hasil/`, `model/`, `*.tgz`, dan `*.zip` tidak pernah di-commit (set uji
  memuat pertanyaan mahasiswa sungguhan; checkpoint ±650 MB).
- Commit ditulis atas nama pemilik repo saja. Jangan menambahkan trailer `Co-Authored-By`
  atau baris atribusi AI ("Generated with Claude Code") di commit maupun pull request, dan
  jangan mengubah `user.name`/`user.email`.
- Pesan commit dalam bahasa Inggris, seperti repo api: subjek imperatif, huruf besar di
  awal, maksimal 72 karakter, tanpa titik di akhir; isi dibungkus 72 kolom bila perlu.
- Stage file per path (bukan `git add -A`). Usulkan commit dan push, lalu tunggu
  persetujuan pemilik.
- Cek sebelum commit: `uvx ruff check .` dan `uvx ruff format --check .`.
