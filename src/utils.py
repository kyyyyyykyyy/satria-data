import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

def calculate_macro_f1(y_true, y_pred):
    """Menghitung Macro-Averaged F1-Score sesuai dengan metrik resmi kompetisi."""
    return f1_score(y_true, y_pred, average='macro')

class FocalLoss(nn.Module):
    """Focal Loss + Label Smoothing untuk mengatasi data imbalance dan noisy labels."""
    def __init__(self, alpha=None, gamma=2.0, smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.alpha = alpha # Bobot kelas terpisah jika diperlukan

    def forward(self, logits, targets):
        num_classes = logits.size(-1)
        
        # Menerapkan Label Smoothing secara matematis pada target
        with torch.no_grad():
            oh_targets = F.one_hot(targets, num_classes=num_classes).float()
            oh_targets = oh_targets * (1.0 - self.smoothing) + self.smoothing / num_classes

        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        # Komponen Focal Loss untuk memprioritaskan sampel yang sulit dipelajari
        focal_weight = (1.0 - probs) ** self.gamma
        loss = -oh_targets * log_probs * focal_weight
        
        if self.alpha is not None:
            loss = loss * self.alpha.to(loss.device)
            
        return loss.sum(dim=-1).mean()

def check_submission(submission_path, total_rows=1458):
    """Sanity Checker otomatis untuk memastikan berkas CSV patuh total terhadap regulasi juri."""
    print(f"\n📋 Memulai verifikasi kelayakan berkas: {submission_path}")
    
    if not os.path.exists(submission_path):
        print("❌ ERROR: Berkas CSV tidak ditemukan di direktori target!")
        return False
        
    try:
        df = pd.read_csv(submission_path)
    except Exception as e:
        print(f"❌ ERROR: Berkas rusak atau gagal dibaca oleh sistem. Rincian: {e}")
        return False

    # 1. Validasi Judul Kolom
    expected_cols = ['id', 'predicted']
    if list(df.columns) != expected_cols:
        print(f"❌ ERROR: Format kolom salah! Harusnya {expected_cols}, tetapi terbaca {list(df.columns)}")
        return False

    # 2. Validasi Jumlah Baris (Wajib pas 1.458 citra uji)
    if len(df) != total_rows:
        print(f"❌ ERROR: Kuantitas baris tidak valid! Harusnya tepat {total_rows} baris, tetapi ada {len(df)} baris.")
        return False

    # 3. Validasi Sekuensial ID (Mencegah pergeseran indeks data uji)
    expected_ids = np.arange(1, total_rows + 1)
    if not np.array_equal(df['id'].values, expected_ids):
        print("❌ ERROR: Urutan indeks ID terputus atau bergeser! Wajib berurutan dari 1 sampai 1458.")
        return False

    # 4. Validasi Ranah Label Prediksi (Hanya boleh bernilai integer 0, 1, atau 2)
    invalid_preds = df[~df['predicted'].isin([0, 1, 2])]
    if not invalid_preds.empty:
        print(f"❌ ERROR: Terdeteksi nilai prediksi ilegal di luar domain kelas [0, 1, 2]!\n{invalid_preds}")
        return False

    print("✅ VALIDASI BERHASIL! Berkas submission lolos uji standarisasi panitia. Siap diunggah!")
    return True