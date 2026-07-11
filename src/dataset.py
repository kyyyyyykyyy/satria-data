import os
import cv2
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def safe_read_image(image_path, flag=cv2.IMREAD_COLOR):
    """Membaca gambar menggunakan byte stream agar aman dari karakter Unicode/aneh di Windows."""
    try:
        img_array = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, flag)
        return img
    except Exception:
        return None

def get_blur_score(image_path):
    """Menghitung tingkat kekaburan gambar menggunakan Variance of Laplacian."""
    image = safe_read_image(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return 0
    return cv2.Laplacian(image, cv2.CV_64F).var()

class SolidWasteDataset(Dataset):
    def __init__(self, image_paths, labels=None, transform=None, is_train=True, blur_threshold=12.0):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.is_train = is_train
        
        # Pemicu Data Cleaning otomatis khusus untuk Data Latih
        if self.is_train and labels is not None:
            clean_paths = []
            clean_labels = []
            print("🔍 Memulai Quality Gate: Memeriksa data corrupt & blur ekstrem...")
            
            for path, label in zip(image_paths, labels):
                if get_blur_score(path) >= blur_threshold:
                    clean_paths.append(path)
                    clean_labels.append(label)
            
            print(f"✅ Quality Gate Selesai! Mengeliminasi {len(image_paths) - len(clean_paths)} gambar noise.")
            self.image_paths = clean_paths
            self.labels = clean_labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Menggunakan safe read agar kebal dari nama file berkarakter aneh
        image = safe_read_image(img_path, cv2.IMREAD_COLOR)
        
        # Antispasi jika file benar-benar rusak total, buatkan matriks hitam kosong
        if image is None:
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Terapkan Augmentasi Albumentations
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        if self.labels is not None:
            label = self.labels[idx]
            return image, torch.tensor(label, dtype=torch.long)
            
        return image, img_path

def get_train_transforms(img_size=224):
    """Heavy Augmentation Engine versi Albumentations 2.0+."""
    return A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.5),
        A.GaussianBlur(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def get_valid_transforms(img_size=224):
    """Standarisasi ukuran validasi menggunakan parameter height & width sesuai regulasi v2.0."""
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])