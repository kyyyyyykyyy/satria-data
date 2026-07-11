# 🌍 Automated Solid Waste Classification System
## BDC Satria Data 2026

<div align="center">

# ♻️ Hybrid Deep Learning Ensemble for Solid Waste Classification

<img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-2.x-red?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/CUDA-12.4-green?style=for-the-badge&logo=nvidia"/>
<img src="https://img.shields.io/badge/XGBoost-GPU-orange?style=for-the-badge"/>
<img src="https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=for-the-badge&logo=huggingface"/>
<img src="https://img.shields.io/badge/Albumentations-2.0-blueviolet?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-success?style=for-the-badge"/>

### 🚀 BDC Satria Data 2026 Competition Project

Hybrid Ensemble Architecture combining **ConvNeXt + Swin Transformer + Artificial Neural Network + XGBoost** with an automated **Vision Language Model Data Auditor**.

</div>

---

# 📖 Table of Contents

- Overview
- Competition Background
- Team
- Dataset
- Technology Stack
- System Architecture
- Pipeline
- Feature Engineering
- Training Strategy
- Data Quality System
- Results
- Directory Structure
- Installation
- Training
- Inference
- Reproducibility
- Future Improvements
- License

---

# 🚀 Overview

Indonesia produces millions of tons of solid waste every year. Manual waste sorting is inefficient, inconsistent, and expensive. Computer Vision offers an opportunity to automate waste classification with high accuracy.

This project was developed for **BDC Satria Data 2026**, implementing a **State-of-the-Art Hybrid Ensemble System** capable of classifying waste images into three categories:

| Label | Class |
|--------|--------|
| 0 | Recyclable |
| 1 | Electronic |
| 2 | Organic |

Unlike conventional CNN classifiers, our system combines multiple feature extractors and machine learning models into one robust pipeline.

---

# 🎯 Competition Background

The challenge requires participants to classify waste images into predefined categories using Machine Learning or Deep Learning.

Main objectives:

- High Macro F1 Score
- Robust generalization
- Efficient GPU utilization
- Reproducible training
- Clean engineering pipeline

---

# 👥 Team

Developed by

| Name | Role |
|--------|------|
| **Muhamad Adzky Maulana** | Lead Machine Learning Engineer |
| **Muhammad Dzaky Mubaraq** | AI Architect & Pipeline Engineer |
| **Muhammad Asyraf** | Data & Infrastructure Specialist |

---

# 📊 Dataset

Dataset consists of approximately

| Class | Images |
|--------|---------|
| ♻️ Recyclable | 9,999 |
| 💻 Electronic | 3,959 |
| 🌱 Organic | 12,567 |

Total Training Images:

**≈26,525 Images**

Test Images:

**1,458 Images**

---

# 🛠 Technology Stack

| Component | Technology |
|------------|------------|
| Programming Language | Python 3.13 |
| Deep Learning | PyTorch |
| GPU Backend | CUDA 12.4 |
| CNN Backbone | ConvNeXt Base |
| Vision Transformer | Swin Transformer Base |
| Tabular Model | XGBoost GPU |
| Image Processing | OpenCV |
| Augmentation | Albumentations |
| Data Audit | Qwen2-VL-2B |
| Quantization | BitsAndBytes |
| Metrics | Macro F1 Score |
| Validation | Stratified 5-Fold |

---

# 🧠 Overall System Architecture

```
Input Image
      │
      ▼
Image Quality Gate
      │
      ▼
Albumentations Pipeline
      │
      ▼
─────────────────────────────────────
│                                   │
│      ConvNeXt Base                │
│                                   │
─────────────────────────────────────
                │
                │ Feature Vector
                ▼
─────────────────────────────────────
│                                   │
│     Swin Transformer Base         │
│                                   │
─────────────────────────────────────
                │
                ▼

Feature Concatenation

                │
                ▼

Latent Feature Space

         ┌─────────────┐
         │             │
         ▼             ▼

Custom ANN      XGBoost GPU

         │             │
         └──────┬──────┘

         Soft Voting Ensemble

                │

        Test Time Augmentation

                │

          Final Prediction
```

---

# ⚙ Training Pipeline

Our complete pipeline consists of

```
Dataset

↓

Safe Image Reader

↓

Image Validation

↓

Quality Gate

↓

Albumentations

↓

Dual Backbone Feature Extraction

↓

Feature Fusion

↓

ANN Training

↓

XGBoost Training

↓

5 Fold Cross Validation

↓

Soft Voting Ensemble

↓

Submission.csv
```

---

# ✨ Main Features

## Dual Vision Backbone

Instead of relying on a single model, we combine

- ConvNeXt Base
- Swin Transformer Base

This provides

- Local texture understanding
- Global contextual understanding

making the learned representation significantly richer.

---

## Hybrid Ensemble

Instead of directly predicting from Deep Learning features, we perform

Deep Features

↓

Artificial Neural Network

+

XGBoost GPU

↓

Soft Voting

which consistently improves robustness.

---

## Automated Dataset Auditor

One unique component of this repository is the automated dataset auditing system.

Powered by

- Qwen2-VL-2B
- 4-bit Quantization
- HuggingFace Transformers

Capabilities

- Detect potential label errors
- Detect noisy samples
- Assist manual dataset cleaning
- GPU friendly (4GB VRAM)

---

# 📈 Regularization Strategy

To minimize overfitting we combine

- Label Smoothing
- Focal Loss
- Weight Decay
- Dropout
- Early Stopping
- ReduceLROnPlateau
- Stratified KFold
- Test Time Augmentation

---

# 📈 Advantages

✅ Hybrid CNN + Vision Transformer

✅ GPU Accelerated XGBoost

✅ Extremely memory efficient

✅ Robust ensemble

✅ Automatic LR Scheduler

✅ Automatic Early Stopping

✅ Automated Data Auditor

✅ Unicode-safe image loading

✅ Corrupted image protection

✅ Reproducible pipeline

---

# ⚠ Limitations

- Initial feature extraction requires longer preprocessing time.
- Ensemble checkpoints consume more storage.
- Requires NVIDIA GPU for optimal performance.
- VLM auditing is slower than conventional preprocessing.

---

# 🏆 Experimental Results

## Cross Validation Performance

| Fold | Macro F1 |
|------|----------|
| Fold 1 | **XX.XX%** |
| Fold 2 | **XX.XX%** |
| Fold 3 | **XX.XX%** |
| Fold 4 | **XX.XX%** |
| Fold 5 | **XX.XX%** |

Average Macro F1

**XX.XX%**

---

## Training Configuration

| Hyperparameter | Value |
|---------------|-------|
| Epoch | 50 |
| Batch Size | 32 |
| Optimizer | AdamW |
| Learning Rate | 1e-3 |
| Weight Decay | 1e-4 |
| Dropout | 0.4 / 0.3 |
| Label Smoothing | 0.1 |
| Scheduler | ReduceLROnPlateau |
| Validation | Stratified 5 Fold |

---

## Model Components

| Model | Purpose |
|--------|----------|
| ConvNeXt Base | Feature Extraction |
| Swin Transformer Base | Feature Extraction |
| ANN | Classification |
| XGBoost | Classification |
| Soft Voting | Final Prediction |

---

# 📂 Directory Structure

```
satria-data/

│
├── data/
│   ├── train/
│   │   ├── 0_Recyclable/
│   │   ├── 1_Electronic/
│   │   └── 2_Organic/
│   │
│   └── test/
│
├── checkpoints/
│   ├── ann_fold_0.pt
│   ├── ann_fold_1.pt
│   ├── ann_fold_2.pt
│   ├── ann_fold_3.pt
│   ├── ann_fold_4.pt
│   ├── xgb_fold_0.pkl
│   ├── xgb_fold_1.pkl
│   ├── xgb_fold_2.pkl
│   ├── xgb_fold_3.pkl
│   └── xgb_fold_4.pkl
│
├── src/
│   ├── dataset.py
│   ├── extractors.py
│   ├── models.py
│   ├── utils.py
│   ├── auditor.py
│   └── __init__.py
│
├── train_hybrid.py
├── inference_ensemble.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 💻 Minimum Hardware

| Component | Requirement |
|-----------|-------------|
| OS | Windows 10 / Windows 11 |
| Python | 3.13 |
| GPU | RTX 2050 or higher |
| CUDA | 12.4 |
| VRAM | 4 GB minimum |
| RAM | 16 GB recommended |

---

# 📦 Installation

Clone repository

```bash
git clone https://github.com/yourusername/satria-data.git

cd satria-data
```

Install dependencies

```bash
py -3.13 -m pip install -r requirements.txt
```

Install CUDA PyTorch

```bash
py -3.13 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Install VLM dependencies

```bash
py -3.13 -m pip install bitsandbytes accelerate qwen-vl-utils
```

---

# 🏋 Training

Run

```bash
py -3.13 train_hybrid.py
```

Pipeline automatically performs

- Stratified 5 Fold
- Feature Extraction
- ANN Training
- XGBoost Training
- Early Stopping
- LR Scheduler
- Checkpoint Saving

---

# 🔮 Inference

Place test images inside

```
data/test/
```

Then run

```bash
py -3.13 inference_ensemble.py
```

Output

```
submission.csv
```

---

# 📊 Outputs Generated

During training

```
✔ Feature Cache

✔ ANN Checkpoints

✔ XGBoost Models

✔ Fold Metrics

✔ Training Logs

✔ Validation Scores
```

During inference

```
✔ Prediction Probabilities

✔ Soft Voting

✔ Submission.csv
```

---

# 🔬 Reproducibility

Random seeds are fixed for

- NumPy
- Python
- Torch
- CUDA

allowing reproducible experiments across runs.

---

# 🚀 Future Improvements

- ConvNeXt V2
- EVA-02 Vision Transformer
- CatBoost Ensemble
- Knowledge Distillation
- ONNX Deployment
- TensorRT Optimization
- Real-time Webcam Inference
- Streamlit Dashboard
- Mobile Deployment
- Docker Support

---

# 📚 Citation

If this repository helps your research or competition, please consider citing this project.

---

# 📄 License

Released under the **MIT License**.

---

<div align="center">

### ⭐ If you find this project useful, don't forget to leave a star!

**Built with ❤️ for BDC Satria Data 2026**

</div>