import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.cuda.amp import autocast, GradScaler # Vũ khí tăng tốc cho kiến trúc Ampere
from tqdm import tqdm
import os
from diffusers import UNet2DModel

# --- HYPERPARAMETERS CHO A6000 ---
IMG_SIZE = 128          # 128x128 hoặc 256x256 (Tùy dataset CelebA hay FFHQ)
BATCH_SIZE = 64         # A6000 48GB gánh 64 hoặc 128 thoải mái ở 128x128
EPOCHS = 500
TIMESTEPS = 1000        # T = 1000 như paper
LR = 2e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
class DDPM_Scheduler:
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.num_timesteps = num_timesteps
        self.device = device
        
        # Lịch trình beta tuyến tính như paper
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0) # Đây chính là \bar{\alpha}
        
        # Căn bậc 2 chuẩn bị cho công thức Reparameterization
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def add_noise(self, x_start, t, noise):
        """
        Công thức: x_t = sqrt(\bar{\alpha}_t) * x_0 + sqrt(1 - \bar{\alpha}_t) * epsilon
        """
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        
        x_t = sqrt_alpha_cumprod_t * x_start + sqrt_one_minus_alpha_cumprod_t * noise
        return x_t
def build_unet():
    model = UNet2DModel(
        sample_size=IMG_SIZE,  
        in_channels=3,
        out_channels=3, # Dự đoán nhiễu epsilon (cùng số kênh với ảnh)
        layers_per_block=2,  
        # Kiến trúc Downsampling và Upsampling
        block_out_channels=(128, 128, 256, 256, 512, 512), 
        down_block_types=(
            "DownBlock2D", "DownBlock2D", "DownBlock2D", "DownBlock2D",
            "AttnDownBlock2D", "DownBlock2D" # Self-Attention ở độ phân giải thấp
        ),
        up_block_types=(
            "UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D",
            "UpBlock2D", "UpBlock2D"
        ),
    )
    return model.to(DEVICE)
def train_diffusion():
    # 1. Khởi tạo Model, Scheduler, Optimizer
    model = build_unet()
    scheduler = DDPM_Scheduler(num_timesteps=TIMESTEPS, device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = GradScaler() # Khởi tạo Scaler cho Mixed Precision
    
    # 2. Chuẩn bị Dữ liệu (Ví dụ dùng dataset ảnh mặt người trong thư mục 'data/faces')
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) # Scale về [-1, 1]
    ])
    dataset = datasets.ImageFolder(root="data/", transform=transform)
    # A6000 có thể chạy num_workers = 8 hoặc 16 để nạp data cho kịp GPU
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)

    print(f"Bắt đầu train trên {DEVICE} - Dataset size: {len(dataset)}")
    
    for epoch in range(EPOCHS):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for step, (images, _) in enumerate(pbar):
            images = images.to(DEVICE)
            
            # A. Random bước thời gian t cho từng ảnh trong batch
            t = torch.randint(0, TIMESTEPS, (images.shape[0],), device=DEVICE).long()
            
            # B. Tạo nhiễu thật ngẫu nhiên (epsilon)
            noise = torch.randn_like(images).to(DEVICE)
            
            # C. Phá hủy ảnh: Thêm nhiễu vào ảnh gốc để tạo x_t
            x_t = scheduler.add_noise(images, t, noise)
            
            optimizer.zero_grad()
            
            # D. Forward pass qua U-Net với Mixed Precision
            with autocast():
                # U-Net dự đoán nhiễu. Truyền x_t và t vào.
                predicted_noise = model(x_t, t).sample 
                
                # Hàm Loss L_simple: Mean Squared Error giữa nhiễu thật và nhiễu dự đoán
                loss = F.mse_loss(predicted_noise, noise)
            
            # E. Backward pass an toàn với Scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            pbar.set_postfix({"Loss": loss.item()})
            
        # Lưu model checkpoint mỗi 10 epoch
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"ddpm_a6000_epoch_{epoch+1}.pt")
            print("Đã lưu Checkpoint!")