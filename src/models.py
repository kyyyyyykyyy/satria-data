import torch
import torch.nn as nn

class CustomANNClassifier(nn.Module):
    def __init__(self, input_dim=2048, num_classes=3):
        super().__init__()
        
        # Multi-Layer Perceptron (MLP) tangguh pencegah Overfit
        self.mlp = nn.Sequential(
            # Lapisan Pertama: Menerima gabungan fitur 2048 dimensi
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.4), # Mencegah ketergantungan berlebih pada pixel tertentu
            
            # Lapisan Kedua: Pemetaan pola non-linear yang lebih spesifik
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.3),
            
            # Lapisan Output: Mengeluarkan logits untuk 3 kelas sampah
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        return self.mlp(x)