# Indonesian YouTube Comments Sarcasm Detection Dataset

## Deskripsi
Dataset ini berisi komentar YouTube berbahasa Indonesia yang telah melalui tahapan *preprocessing* dan pelabelan otomatis untuk tugas deteksi sarkasme. Dataset digunakan dalam penelitian deteksi sarkasme dengan model IndoBERT (IndoNLU dan IndoLEM) serta evaluasi berbagai strategi mitigasi ketidakseimbangan kelas.

- **Total data**: 5.291 komentar
- **Label**:
  - `0`: Non-sarkas
  - `1`: Sarkas
- **Sumber**: Komentar YouTube. Pelabelan dilakukan dengan model GPT-4o berdasarkan kriteria sarkasme yang telah didefinisikan (lihat Bab 3 tesis terkait).

## Struktur Folder
```
zenodo_upload/
├── dataset/
│   └── sarcasm_dataset.csv            # Dataset utama (imbalanced)
├── splits/
│   ├── imbalance/
│   │   ├── train.csv                  # Split untuk skenario imbalanced & class weight
│   │   └── eval.csv
│   └── under_sampling/
│       ├── train.csv                  # Split untuk skenario under sampling (balanced)
│       └── eval.csv
└── README.md
```

### File
- `dataset/sarcasm_dataset.csv`: Dataset utama (imbalanced). Digunakan untuk skenario:
  - Imbalanced (tanpa penyeimbangan)
  - Class weighting (penyeimbangan via bobot loss)
- `splits/imbalance/train.csv` dan `splits/imbalance/eval.csv`: Split stratified 85/15 dari dataset utama. Cocok untuk eksperimen imbalanced dan class weighting.
- `splits/under_sampling/train.csv`: Subset dari `imbalance/train.csv` dengan under sampling pada kelas mayoritas agar seimbang.
- `splits/under_sampling/eval.csv`: Set evaluasi yang sama dengan skenario imbalanced (tidak diubah).

## Cara Penggunaan
### 1. Imbalanced / Class Weight
Gunakan `splits/imbalance/train.csv` dan `splits/imbalance/eval.csv`. Untuk class weight, gunakan split yang sama, terapkan bobot kelas saat training.

### 2. Under Sampling
Gunakan `splits/under_sampling/train.csv` dan `splits/under_sampling/eval.csv`. Split ini sudah seimbang pada data latih.

### 3. Custom Split
Anda bisa membuat split baru dari `dataset/sarcasm_dataset.csv` dengan stratifikasi sesuai kebutuhan.

## Format CSV
Setiap file CSV memiliki kolom:
- `id`: ID unik komentar
- `text`: Teks komentar (hasil preprocessing)
- `label`: 0 (non-sarkas) atau 1 (sarkas)

## Lisensi
CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International License)

## Cara Mengutip
Jika menggunakan dataset ini, silakan kutip dengan format berikut (sesuaikan dengan DOI Zenodo setelah publikasi):

```
[Your Name], "Indonesian YouTube Comments Sarcasm Detection Dataset", Zenodo, 2025. DOI: [DOI Zenodo Anda]
```

## Catatan
- Dataset ini dirancang untuk penelitian akademis dan non-komersial.
- Untuk detail preprocessing dan pedoman pelabelan, lihat Bab 3 pada tesis terkait.
- Jika Anda menggunakan split yang disediakan, harap mencantumkan bahwa split dibuat dengan rasio 85/15 dan stratifikasi berdasarkan label.
