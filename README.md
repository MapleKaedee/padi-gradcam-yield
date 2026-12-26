# Integrasi Klasifikasi Penyakit Daun Padi (PyTorch + Grad-CAM) & Prediksi Kehilangan Hasil Panen

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MapleKaedee/padi-gradcam-yield/blob/main/colab_runner.ipynb)

Implementasi modular berbasis **PyTorch** untuk eksperimen dua tahap pada naskah *Integrasi Klasifikasi Penyakit Daun Padi Berbasis Deep Learning dan Grad-CAM dengan Model Prediksi Kehilangan Hasil Panen*, dirancang untuk dijalankan di **Google Colab (GPU)**.

## Struktur Modul

| File | Fungsi |
| :--- | :--- |
| `config.py` | Konfigurasi terpusat (`ExperimentConfig`), path Google Drive/Colab, seed, hyperparameter, dan helper perangkat |
| `download_data.py` | Mengunduh, mengekstrak, dan memvalidasi dataset **Paddy Doctor** (5 kelas target) via Kaggle API |
| `dataset.py` | Stratified split `70% / 15% / 15%` (`splits.csv`), augmentasi data latih, *inverse-frequency class weights*, dan `DataLoader` |
| `models.py` | Factory transfer learning (`MobileNetV3-Large`, `EfficientNetB0`, `ResNet50`), target layer Grad-CAM, hitung parameter, loader checkpoint |
| `train_stage1.py` | Training Tahap 1 dengan **Weighted Cross-Entropy**, `AdamW`, `CosineAnnealingLR`, `AMP`, dan *early stopping* (val Macro F1) |
| `evaluate_stage1.py` | Evaluasi test set, confusion matrix 300 dpi, benchmark latensi batch size 1 (`torch.cuda.synchronize()`), ekspor **Tabel 4.1** |
| `gradcam_utils.py` | Grad-CAM murni PyTorch, segmentasi mask daun HSV (hijau–kuning–cokelat + morfologi + fallback `<5%`), skor **`S_inf` Opsi B**, grid visualisasi |
| `stage2_dataset.py` | Generator simulasi agronomi *disease-loss* berbasis prediksi **out-of-sample** (`val` + `test`) atau loader CSV data riil (*plug-and-play*) |
| `train_stage2.py` | Regresi `XGBoost` & `PyTorch TabularMLP`, 5-fold CV tanpa *data leakage*, uji ablasi **Skenario A vs B**, ekspor **Tabel 4.3** & grafik |
| `run_all.py` | Orkestrator CLI untuk menjalankan seluruh pipeline atau tahap tertentu |
| `colab_runner.ipynb` | Notebook runner siap pakai di Google Colab |

---

## Panduan Menjalankan di Google Colab

### 1. Persiapan Wajib di Kaggle
1. Buat akun Kaggle dan masuk ke **Settings → API → Create New Token** untuk mengunduh file `kaggle.json`.
2. Buka halaman kompetisi **[Paddy Doctor: Paddy Disease Classification](https://www.kaggle.com/competitions/paddy-disease-classification/rules)** lalu klik **Join Competition / Accept Rules** (cukup sekali; wajib agar `kaggle competitions download` tidak gagal HTTP 403).

### 2. Menjalankan via `colab_runner.ipynb`
1. Klik badge **Open In Colab** di bagian atas README ini (atau buka [tautan langsung Colab](https://colab.research.google.com/github/MapleKaedee/padi-gradcam-yield/blob/main/colab_runner.ipynb)).
2. Aktifkan akselerator GPU: **Runtime → Change runtime type → T4 GPU**.
3. Jalankan sel secara berurutan. Notebook akan otomatis meng-*clone* repositori ini ke `/content/padi-gradcam-yield`, mengunduh dataset ke SSD lokal Colab (`/content/data/paddy_doctor`) agar pelatihan cepat, dan menyimpan seluruh checkpoint `.pt`, tabel CSV/Markdown, serta grafik 300 dpi secara persisten ke Google Drive (`/content/drive/MyDrive/padi_gradcam_yield_outputs`).

---

## Penggunaan CLI (Alternatif)

```bash
# Seluruh pipeline end-to-end
python run_all.py --data-dir /content/data/paddy_doctor --output-dir /content/drive/MyDrive/padi_gradcam_yield_outputs

# Menjalankan tahap tertentu saja
python run_all.py --stages download
python run_all.py --stages train1 eval1
python run_all.py --stages gradcam stage2
```

---

## Mode Data Riil Tahap 2 (*Plug-and-Play*)

Secara bawaan, `stage2_dataset.py` menggunakan generator simulasi agronomi berbasis kurva *disease-loss* yang terdokumentasi di `stage2/stage2_simulation_metadata.json` dan dipasangkan dengan prediksi *out-of-sample* (`val` + `test`) Tahap 1.

Apabila Anda sudah memiliki data cuaca dan kehilangan hasil panen riil (mis. BMKG/BPS/ubinan), berikan path CSV melalui `--stage2-csv`:

```bash
python train_stage2.py --output-dir /content/drive/MyDrive/padi_gradcam_yield_outputs --stage2-csv /content/drive/MyDrive/data_panen_riil.csv
```

Kolom wajib pada CSV riil:
`suhu`, `curah_hujan`, `kelembapan`, `fase_tanam`, `pred_label`, `pred_prob`, `s_inf`, `yield_loss_pct` (opsional: `prob_normal`, `prob_bacterial_leaf_blight`, `prob_blast`, `prob_brown_spot`, `prob_tungro`).

---

## Pemetaan Output ke Draft Paper

| Bagian Naskah | File Output |
| :--- | :--- |
| **Tabel 4.1** (Klasifikasi Tahap 1) | `tables/tabel_4_1_perbandingan_model.md` & `.csv` |
| Kurva pelatihan & Confusion Matrix | `stage1/*_training_curves.png`, `stage1/*_confusion_matrix.png`, `stage1/stage1_model_comparison.png` |
| **Subbab 4.2** (Grad-CAM & `S_inf`) | `gradcam/gradcam_grid_per_class.png`, `gradcam/gradcam_grid_misclassified.png`, `gradcam/sinf_distribution_per_class.png`, `tables/ringkasan_skor_sinf_per_kelas.csv` |
| **Tabel 4.3** (Uji Ablasi Tahap 2) | `tables/tabel_4_3_uji_ablasi.md` & `.csv` |
| Visualisasi & Feature Importance Tahap 2 | `stage2/stage2_ablation_comparison.png`, `stage2/stage2_pred_vs_actual.png`, `stage2/xgboost_feature_importance_skenario_b.png` |

## Catatan Metodologi
- **Skor keparahan `S_inf` (Opsi B):** Dihitung dari rasio piksel aktivasi Grad-CAM `>= 0.5` di dalam mask daun HSV (menggabungkan jaringan hijau–kuning dan lesi cokelat–kuning; fallback ke seluruh citra bila luas mask `< 5%`). Bila prediksi kelas adalah `normal`, heatmap diambil dari kelas penyakit dengan probabilitas tertinggi. Nilai akhir dikalikan `(1 - P(normal))` sehingga kontinu di `[0, 1]` dan mendekati `0` pada daun sehat.
- **Pencegahan *data leakage*:** Bobot kelas dihitung hanya dari split `train`; fitur Tahap 2 diekstrak hanya dari prediksi *out-of-sample* (`val` + `test`); `StandardScaler`/`OneHotEncoder` dan validasi *early stopping* `TabularMLP` selalu di-*fit* secara ketat di dalam masing-masing fold CV.
