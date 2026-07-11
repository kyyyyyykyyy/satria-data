import os
import glob
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Memanggil modul internal buatan kita resmi dari package src
from src.dataset import SolidWasteDataset, get_valid_transforms
from src.extractors import DualVisionExtractor
from src.models import CustomANNClassifier
from src.utils import check_submission

# ==========================================
# 1. CONFIGURATION & CONFIG (Global Constants)
# ==========================================
IMG_SIZE = 224
NUM_CLASSES = 3
BATCH_SIZE = 32

# Proporsi bobot hasil tuning lokal terbaik
WEIGHT_ANN = 0.6 
WEIGHT_XGB = 0.4

# ==========================================
# 2. MAIN EXECUTION ENGINE
# ==========================================
if __name__ == '__main__':
    # Tentukan device di dalam guard agar sub-proses sinkron
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Memulai Mesin Inferensi pada perangkat: {device}")

    # 🔎 DISCOVER & SORT TEST IMAGES
    print("\n🔍 Memindai data uji (Test Data)...")
    test_folder = os.path.join('data', 'test', '*.jpg')
    test_files = glob.glob(test_folder)

    if len(test_files) == 0:
        raise FileNotFoundError("❌ Waduh bro, data gambar di folder data/test/ masih kosong! Isi dulu bro.")

    # Trick sorting cerdas agar file '1.jpg' sampai '1458.jpg' urut secara numerik
    test_files.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    print(f"✅ Berhasil memuat {len(test_files)} citra uji dengan urutan sekuensial aman.")

    # 🧠 INITIALIZE MODELS & BACKBONES
    extractor_model = DualVisionExtractor().to(device)
    extractor_model.eval()

    ann_models = []
    xgb_models = []

    print("\n🧠 Memuat berkas bobot 5-Fold dari folder checkpoints...")
    for fold in range(5):
        # Load ANN Head
        ann = CustomANNClassifier(input_dim=2048, num_classes=NUM_CLASSES).to(device)
        ann.load_state_dict(torch.load(f'checkpoints/ann_fold_{fold}.pt', map_location=device))
        ann.eval()
        ann_models.append(ann)
        
        # Load XGBoost Binary
        with open(f'checkpoints/xgb_fold_{fold}.pkl', 'rb') as f:
            xgb = pickle.load(f)
        xgb_models.append(xgb)
        
    print("✅ Semua model sukses masuk ke memori sistem.")

    # ⚡ INFERENCE WITH TRIPLE CROSS-CHECK (TTA + ENSEMBLE)
    transform_normal = get_valid_transforms(IMG_SIZE)

    # Set is_train=False agar data uji tidak tersaring oleh Quality Gate data latih
    test_ds = SolidWasteDataset(test_files, labels=None, transform=transform_normal, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    accumulated_probs = np.zeros((len(test_files), NUM_CLASSES))

    print("\n⚡ Menjalankan proses inferensi berlapis (Ensemble + TTA)...")
    current_idx = 0

    # Mengunci gradient tracking secara global untuk menghemat resource GPU
    with torch.no_grad():
        for images, _ in tqdm(test_loader, desc="🔮 Predicting"):
            batch_size = images.size(0)
            images = images.to(device)
            
            # --- Cross-Check 1: Test-Time Augmentation (TTA) via Horizontal Flip Tensor ---
            images_flipped = torch.flip(images, dims=[3]) 
            
            # Ekstrak Fitur Laten dari gambar asli dan gambar terbalik
            features_orig = extractor_model(images).cpu().numpy()
            features_flip = extractor_model(images_flipped).cpu().numpy()
            
            # Inisialisasi wadah probabilitas lokal per batch
            batch_ann_probs = np.zeros((batch_size, NUM_CLASSES))
            batch_xgb_probs = np.zeros((batch_size, NUM_CLASSES))
            
            # --- Cross-Check 2: Loop 5-Fold Models ---
            for fold in range(5):
                # Konversi array numpy ke tensor secara aman dengan deklarasi float32 eksplisit
                tensor_orig = torch.tensor(features_orig, dtype=torch.float32).to(device)
                tensor_flip = torch.tensor(features_flip, dtype=torch.float32).to(device)
                
                ann_logits_orig = ann_models[fold](tensor_orig)
                ann_logits_flip = ann_models[fold](tensor_flip)
                
                ann_p_orig = torch.softmax(ann_logits_orig, dim=-1).cpu().numpy()
                ann_p_flip = torch.softmax(ann_logits_flip, dim=-1).cpu().numpy()
                
                # Gabungkan skor TTA untuk model ANN
                batch_ann_probs += (ann_p_orig + ann_p_flip) / 2.0
                
                # Prediksi XGBoost Tabular
                xgb_p_orig = xgb_models[fold].predict_proba(features_orig)
                xgb_p_flip = xgb_models[fold].predict_proba(features_flip)
                
                # Gabungkan skor TTA untuk model XGBoost
                batch_xgb_probs += (xgb_p_orig + xgb_p_flip) / 2.0
                
            # Mencari nilai rata-rata dari total 5 lipatan data
            batch_ann_probs /= 5.0
            batch_xgb_probs /= 5.0
            
            # --- Cross-Check 3: Weighted Soft-Voting ---
            batch_final_probs = (WEIGHT_ANN * batch_ann_probs) + (WEIGHT_XGB * batch_xgb_probs)
            
            # Masukkan ke matriks akumulator utama projek
            accumulated_probs[current_idx : current_idx + batch_size] = batch_final_probs
            current_idx += batch_size
            
            # Membersihkan sisa sampah tensor di VRAM GPU secara instan agar adem di RTX 2050
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # Menentukan keputusan kelas final berdasarkan probabilitas tertinggi
    final_predictions = np.argmax(accumulated_probs, axis=1)

    # 💾 EXPORT & AUTOMATED SANITY CHECK
    print("\n💾 Menyusun berkas submission_NamaTim.csv...")
    submission_df = pd.DataFrame({
        'id': np.arange(1, len(test_files) + 1),
        'predicted': final_predictions
    })

    output_path = 'submission_NamaTim.csv'
    submission_df.to_csv(output_path, index=False)

    # Memanggil fungsi pengecekan kualitas berkas di modul utils
    is_valid = check_submission(output_path, total_rows=1458)

    if is_valid:
        print("\nGOKIL! Projek kita udah siap tempur bro! Tinggal kirim ke panitia Satria Data! 🏆🚀")
    else:
        print("\n⚠️ PERINGATAN: Terdeteksi ketidaksesuaian format pada file output. Cek log error di atas!")