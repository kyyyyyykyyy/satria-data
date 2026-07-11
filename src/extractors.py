import torch
import torch.nn as nn
import timm

class DualVisionExtractor(nn.Module):
    def __init__(self, convnext_name='convnext_base', swin_name='swin_base_patch4_window7_224', pretrained=True):
        super().__init__()
        print(f"📦 Mengunduh & memuat backbone CNN: {convnext_name}...")
        # num_classes=0 otomatis mencopot layer klasifikasi terakhir (pooling output langsung)
        self.convnext = timm.create_model(convnext_name, pretrained=pretrained, num_classes=0)
        
        print(f"📦 Mengunduh & memuat backbone Transformer: {swin_name}...")
        self.swin = timm.create_model(swin_name, pretrained=pretrained, num_classes=0)
        
    def forward(self, x):
        # x: Citra input tensor dengan shape [batch_size, 3, 224, 224]
        
        # Ekstrak fitur spasial lokal menggunakan CNN modern
        feat_cnn = self.convnext(x)      # Output shape: [batch_size, 1024]
        
        # Ekstrak fitur konteks global menggunakan Vision Transformer
        feat_trans = self.swin(x)        # Output shape: [batch_size, 1024]
        
        # Gabungkan kedua fitur (Concatenation) di dimensi kolom
        combined_features = torch.cat((feat_cnn, feat_trans), dim=1) # Output shape: [batch_size, 2048]
        
        return combined_features