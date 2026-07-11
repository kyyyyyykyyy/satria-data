import os
import glob
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from tqdm import tqdm

# Memanggil modul internal buatan kita sendiri
from src.dataset import SolidWasteDataset, get_train_transforms, get_valid_transforms
from src.extractors import DualVisionExtractor
from src.models import CustomANNClassifier
from src.utils import FocalLoss, calculate_macro_f1

# ==========================================
# 1. CONFIGURATION & SEED LOCKING (Global)
# ==========================================
SEED = 42
BATCH_SIZE = 32
EPOCHS_ANN = 100       # Diperpanjang ke 100 Epochs karena sudah dilindungi Early Stopping
IMG_SIZE = 224
NUM_CLASSES = 3
BLUR_THRESHOLD = 12.0  # Batas toleransi kekaburan citra

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Global fallback, tetap didefinisikan di tingkat paling atas
GLOBAL_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 2. FEATURE EXTRACTION PIPELINE HELPER
# ==========================================
def extract_features_pipeline(extractor, dataloader, device):
    """Mengalirkan gambar melewati backbone untuk diekstrak menjadi fitur laten."""
    extractor.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="⚡ Extracting Features"):
            images = images.to(device)
            # Output: [batch_size, 2048]
            features = extractor(images)
            all_features.append(features.cpu().numpy())
            all_labels.append(targets.numpy())
            
    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)

# ==========================================
# 3. CORE TRAINING FUNCTION
# ==========================================
def run_training():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Sistem mendeteksi perangkat akselerasi: {device}")

    # Membuat direktori penyimpanan model secara otomatis
    os.makedirs('checkpoints', exist_ok=True)

    # DISCOVERY DATASET PATHS & LABELS
    print("\n📁 Memindai direktori data latih...")
    class_mapping = {'0_Recyclable': 0, '1_Electronic': 1, '2_Organic': 2}
    image_paths = []
    labels = []

    for class_name, class_idx in class_mapping.items():
        folder_path = os.path.join('data', 'train', class_name, '*')
        files = glob.glob(folder_path)
        print(f"   -> Kelas {class_name}: Ditemukan {len(files)} citra.")
        for f in files:
            image_paths.append(f)
            labels.append(class_idx)

    image_paths = np.array(image_paths)
    labels = np.array(labels)

    # START 5-FOLD HYBRID TRAINING
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"\n🔥 Memulai Pembagian 5-Fold Stratified Cross-Validation...")

    # Inisialisasi Backbone Extractor Tunggal (Frozen) untuk hemat VRAM
    extractor_model = DualVisionExtractor().to(device)
    extractor_model.eval()

    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels)):
        print(f"\n" + "="*50)
        print(f"                  TRAINING FOLD {fold + 1}/5")
        print("="*50)
        
        # Memisahkan path data untuk fold ini
        train_paths, train_labels = image_paths[train_idx], labels[train_idx]
        val_paths, val_labels = image_paths[val_idx], labels[val_idx]
        
        # Bungkus ke custom Dataset
        train_ds = SolidWasteDataset(train_paths, train_labels, transform=get_train_transforms(IMG_SIZE), is_train=True, blur_threshold=BLUR_THRESHOLD)
        val_ds = SolidWasteDataset(val_paths, val_labels, transform=get_valid_transforms(IMG_SIZE), is_train=False)
        
        # Multiprocessing DataLoader
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        
        # A. Proses Ekstraksi Fitur Laten Gambar
        print(f"\n--- [Tahap 1] Ekstraksi Ruang Laten Latih (Fold {fold+1}) ---")
        X_train_feat, y_train = extract_features_pipeline(extractor_model, train_loader, device)
        
        print(f"\n--- [Tahap 1] Ekstraksi Ruang Laten Validasi (Fold {fold+1}) ---")
        X_val_feat, y_val = extract_features_pipeline(extractor_model, val_loader, device)
        
        # B. Pelatihan Jaringan Saraf Tiruan (ANN Classifier Head) dengan Perlindungan Berlapis
        print(f"\n--- [Tahap 2] Memulai Pelatihan ANN Classifier Head (Max {EPOCHS_ANN} Epochs) ---")
        ann_train_ds = TensorDataset(torch.tensor(X_train_feat, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
        ann_train_loader = DataLoader(ann_train_ds, batch_size=64, shuffle=True)
        
        ann_model = CustomANNClassifier(input_dim=2048, num_classes=NUM_CLASSES).to(device)
        criterion = FocalLoss(gamma=2.0, smoothing=0.1)
        optimizer = optim.AdamW(ann_model.parameters(), lr=1e-3, weight_decay=1e-4)
        
        # Pemasangan Poin 7: ReduceLROnPlateau Scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
        
        # Pemasangan Konfigurasi Early Stopping
        patience_limit = 6
        best_val_f1 = 0.0
        patience_counter = 0
        best_ann_state = ann_model.state_dict().copy()

        for epoch in range(EPOCHS_ANN):
            ann_model.train()
            running_loss = 0.0
            for feat_batch, label_batch in ann_train_loader:
                feat_batch, label_batch = feat_batch.to(device), label_batch.to(device)
                
                optimizer.zero_grad()
                outputs = ann_model(feat_batch)
                loss = criterion(outputs, label_batch)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                
            # Evaluasi instan di setiap akhir epoch untuk memantau performa generalisasi
            ann_model.eval()
            with torch.no_grad():
                X_val_tensor = torch.tensor(X_val_feat, dtype=torch.float32).to(device)
                epoch_logits = ann_model(X_val_tensor)
                epoch_preds = torch.argmax(epoch_logits, dim=-1).cpu().numpy()
                epoch_val_f1 = calculate_macro_f1(y_val, epoch_preds)
            
            # Update Scheduler secara dinamis berdasarkan F1-Score validasi saat ini
            scheduler.step(epoch_val_f1)
            
            # Pengecekan rekor akurasi lokal baru
            if epoch_val_f1 > best_val_f1:
                best_val_f1 = epoch_val_f1
                patience_counter = 0
                best_ann_state = ann_model.state_dict().copy()
            else:
                patience_counter += 1
                
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"   Epoch [{epoch+1}/{EPOCHS_ANN}] -> Loss: {running_loss/len(ann_train_loader):.4f} | Val F1: {epoch_val_f1*100:.2f}% (Best: {best_val_f1*100:.2f}%)")
            
            # Eksekusi rem otomatis Early Stopping
            if patience_counter >= patience_limit:
                print(f"   🛑 Early Stopping Aktif di Epoch {epoch+1}! Menghindari Overfitting. Mengunci Val F1 Terbaik: {best_val_f1*100:.2f}%")
                break
                
        # Simpan bobot ANN terbaik yang berhasil didapatkan selama pencarian ke penyimpanan lokal
        torch.save(best_ann_state, f'checkpoints/ann_fold_{fold}.pt')
        
        # Kembalikan model ke keadaan bobot terbaiknya sebelum melakukan prediksi gabungan
        ann_model.load_state_dict(best_ann_state)
        
        # C. Pelatihan Machine Learning Tabular (XGBoost Classifier)
        print(f"\n--- [Tahap 3] Memulai Pelatihan Tabular XGBoost ---")
        xgb_model = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            objective='multi:softprob',
            num_class=NUM_CLASSES,
            random_state=SEED,
            tree_method='hist',
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        xgb_model.fit(X_train_feat, y_train)
        
        # Simpan binary model XGBoost untuk fold ini
        with open(f'checkpoints/xgb_fold_{fold}.pkl', 'wb') as f:
            pickle.dump(xgb_model, f)
            
        # D. Evaluasi Lokal Menggunakan Skema Cross-Check Hasil Prediksi Gabungan
        print(f"\n--- [Tahap 4] Menguji Akurasi Lokal Cross-Check Validasi ---")
        ann_model.eval()
        with torch.no_grad():
            X_val_tensor = torch.tensor(X_val_feat, dtype=torch.float32).to(device)
            ann_logits = ann_model(X_val_tensor)
            ann_probs = torch.softmax(ann_logits, dim=-1).cpu().numpy()
            
        xgb_probs = xgb_model.predict_proba(X_val_feat)
        
        # Kombinasi Soft-Voting Optimal (ANN 60%, XGBoost 40%)
        final_probs = (0.6 * ann_probs) + (0.4 * xgb_probs)
        final_preds = np.argmax(final_probs, axis=1)
        
        fold_f1 = calculate_macro_f1(y_val, final_preds)
        print(f"✨ HASIL AKHIR FOLD {fold+1} -> Local Macro F1-Score Gabungan: {fold_f1 * 100:.2f}%")

    print("\n🏆 PROSES TRAINING SELURUH LIPATAN (5-FOLD) SELESAI SEMPURNA! Checkpoint model aman di folder /checkpoints.")

# ==========================================
# 4. ENTRY POINT
# ==========================================
if __name__ == '__main__':
    run_training()