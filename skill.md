# Technical Specification & System Capabilities (AI Waste Classifier - BDC 2026)

Dokumen ini mendokumentasikan spesifikasi teknis, arsitektur pemodelan hybrid, serta kapabilitas sistem bertenaga AI tingkat tinggi untuk klasifikasi citra sampah padat secara otomatis menjadi tiga kategori utama: *Recyclable* (0), *Electronic* (1), dan *Organic* (2). Sistem dirancang dengan arsitektur **Dual-Mode** untuk memenuhi kebutuhan akurasi kompetisi tingkat tinggi sekaligus kesiapan implementasi industri.

---

## 1. Core Tech Stack & Dependencies

Sistem memanfaatkan ekosistem Python modern dengan pendekatan multi-paradigma (Deep Learning + Tree-Based ML + MLOps):

- **Programming Language:** Python 3.10+
- **Deep Learning Framework:** PyTorch 2.x & PyTorch Lightning
- **Model Registry (Vision Backbones):** `timm` (Torch Image Models)
- **Gradient Boosting Engine:** XGBoost v2.x & LightGBM
- **Inference Optimization:** ONNX Runtime & TensorRT
- **Data Augmentation Engine:** Albumentations Pipeline v1.4+
- **Core Analytics & Serving:** Scikit-Learn, Pandas, NumPy, FastAPI
- **Experiment Tracking:** Weights & Biases (W&B) / MLflow

---

## 2. System Architecture & Dual-Mode Capabilities

### A. Core Data Pipeline & Augmentation
- **Programmatic Noise & Blur Filtering:** Filtering gambar *outlier* ekstrem secara dinamis menggunakan deteksi *Variance of Laplacian* pada fase *data loading* tanpa mengubah struktur fisik dataset asli.
- **Stratified 5-Fold Cross-Validation:** Pembagian data 26.527 citra secara proporsional untuk menjamin distribusi kelas tetap seimbang pada setiap iterasi training.
- **Robust Augmentation Matrix:** Penerapan `RandomResizedCrop`, `HorizontalFlip`, `GaussianBlur`, `MotionBlur`, dan `ColorJitter` untuk melatih resistensi model terhadap gambar buram, resolusi rendah, atau pencahayaan buruk.

### B. Mode 1: Competition Mode (Max-F1 Meta-Ensemble)
Dikhususkan untuk mengejar nilai **Macro-Averaged F1-Score** tertinggi pada data uji:
1. **Deep Feature Extraction:** Pemanfaatan *pre-trained* `convnext_base` (ekstraksi fitur spasial/tekstur lokal) dan `swin_base_patch4_window7_224` (ekstraksi konteks global objek bertumpuk) sebagai *backbone*.
2. **Tabular Deep Features Classifier:** Vektor fitur laten hasil ekstraksi diekspor menjadi representasi tabular terstruktur.
3. **XGBoost & ANN Stacking:** Fitur laten dilatih secara paralel menggunakan jaringan **ANN Head berlapis** (`Linear -> BatchNorm -> SiLU -> Dropout(0.4)`) dan **XGBoost Classifier**. Hasil akhirnya digabungkan melalui *Probability Soft-Voting* untuk menghasilkan keputusan klasifikasi yang kokoh terhadap *noise*.

