import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

# --- 1. Cấu hình & Data (Giữ nguyên, nhưng không cần flatten ảnh) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 64 # Giảm batch size một chút cho CNN
transform = transforms.ToTensor()
train_loader = DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), batch_size=batch_size, shuffle=False)

# --- 2. Kiến trúc CNN-VAE mới "Xịn sò" ---
class CNN_VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super(CNN_VAE, self).__init__()
        
        # Encoder: Dùng Conv2d để nén ảnh 1x28x28
        self.encoder = nn.Sequential(
            # Input: 1 x 28 x 28 -> Output: 16 x 14 x 14 (Stride 2 để downsample)
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Input: 16 x 14 x 14 -> Output: 32 x 7 x 7
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten() # Phẳng hóa để đưa vào lớp Linear cuối cùng
        )
        
        # Flattened size: 32 * 7 * 7 = 1568
        self.fc_mu = nn.Linear(1568, latent_dim)
        self.fc_logvar = nn.Linear(1568, latent_dim)
        
        # Decoder: Dùng ConvTranspose2d để giải nén
        self.decoder_input = nn.Linear(latent_dim, 1568)
        
        self.decoder = nn.Sequential(
            # Unflatten: Input 32 x 7 x 7 -> Output 16 x 14 x 14 (Stride 2 để upsample)
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            # Input 16 x 14 x 14 -> Output 1 x 28 x 28
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid() # Ép về khoảng 0-1
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # x lúc này là ảnh 2D [B, 1, 28, 28], không flatten nữa!
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        
        # Chuẩn bị dữ liệu cho Decoder: đưa z về dạng tensor 4D
        z_projected = self.decoder_input(z)
        z_reshaped = z_projected.view(-1, 32, 7, 7)
        
        return self.decoder(z_reshaped), mu, logvar

# --- 3. Khởi tạo Model, Optimizer, Loss (Giữ nguyên, nhưng đổi loss thành MSE cho ảnh sắc nét hơn) ---
model = CNN_VAE(latent_dim=32).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def loss_function(recon_x, x, mu, logvar):
    # Dùng MSELoss thay vì BCE cho ảnh sắc nét hơn khi dùng CNN
    MSE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    # KLD giữ nguyên
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + KLD

# --- 4. Vòng lặp Huấn luyện (Giữ nguyên, chỉ bỏ data.view(-1, 784)) ---
print("Đang huấn luyện CNN-VAE... Tú đợi tí nhé, chip Iris Xe gánh được!")
model.train()
for epoch in range(1, 30): # Tăng epoch lên một chút vì CNN học lâu hơn
    train_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data) # Feed ảnh gốc [B, 1, 28, 28]
        loss = loss_function(recon_batch, data, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
    print(f'Epoch {epoch}, Loss: {train_loss / len(train_loader.dataset):.4f}')

# --- 5. Trực quan hóa (Giữ nguyên các hàm plot ở cuối file) ---
# ... (Sao chép lại các hàm plot_latent_space và interpolate từ code cũ, nhớ bỏ data.view(-1, 784))
def plot_latent_space(model, loader, latent_dim=10):
    model.eval()
    z_mu, labels = [], []
    
    print("Đang lấy mã ẩn từ tập Test...")
    with torch.no_grad():
        for data, y in loader:
            # CNN-VAE nhận data [B, 1, 28, 28], không cần flatten
            mu, _ = model.encode(data.to(device))
            z_mu.append(mu.cpu().numpy())
            labels.append(y.numpy())
    
    z_mu = np.concatenate(z_mu, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    # Nếu là 10D, dùng t-SNE để nén xuống 2D để vẽ
    if latent_dim > 2:
        print(f"Đang dùng t-SNE để nén {latent_dim}D xuống 2D (Tú đợi tí nhé)...")
        # Chỉ lấy 5000 điểm để chạy cho nhanh, RTX 4050 xử lý t-SNE vèo vèo
        tsne = TSNE(
            n_components=2, 
            perplexity=30.0, 
            max_iter=1000,     # Dùng đúng tên mới này nhé!
            learning_rate='auto', 
            init='pca', 
            random_state=42
        )
        z_plot = tsne.fit_transform(z_mu[:5000])
        labels_plot = labels[:5000]
    else:
        z_plot = z_mu
        labels_plot = labels

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(z_plot[:, 0], z_plot[:, 1], c=labels_plot, cmap='tab10', alpha=0.7, s=10)
    plt.colorbar(scatter)
    plt.title(f"Bản đồ Latent Space ({latent_dim}D -> 2D via t-SNE)")
    plt.show()
def interpolate(model, z1, z2, steps=12):
    model.eval()
    with torch.no_grad():
        # Nội suy tuyến tính giữa z1 và z2
        alphas = torch.linspace(0, 1, steps).to(device)
        
        # Tạo danh sách các vector z trung gian
        # z1, z2 lúc này phải là tensor 10 chiều
        z_list = []
        for a in alphas:
            z_interp = z1 * (1 - a) + z2 * a
            z_list.append(z_interp)
        
        z_tensor = torch.stack(z_list)
        
        # CNN Decoder cần z qua lớp Linear + Reshape trước (đã có trong forward của CNN_VAE)
        # Ở đây mình gọi trực tiếp qua các bước xử lý của Decoder
        z_projected = model.decoder_input(z_tensor)
        z_reshaped = z_projected.view(-1, 32, 7, 7)
        samples = model.decoder(z_reshaped).cpu().numpy().reshape(-1, 28, 28)
        
        plt.figure(figsize=(18, 3))
        for i in range(steps):
            plt.subplot(1, steps, i+1)
            plt.imshow(samples[i], cmap='magma') # Dùng màu magma cho nó "nghệ"
            plt.axis('off')
        plt.show()
def get_digit_centroids(model, loader):
    model.eval()
    centroids = {}
    counts = {}
    
    print("Đang tính toán tâm cụm cho từng chữ số...")
    with torch.no_grad():
        for data, y in loader:
            mu, _ = model.encode(data.to(device))
            mu = mu.cpu()
            y = y.cpu()
            
            for i in range(len(y)):
                label = y[i].item()
                if label not in centroids:
                    centroids[label] = mu[i]
                    counts[label] = 1
                else:
                    centroids[label] += mu[i]
                    counts[label] += 1
                    
    for label in centroids:
        centroids[label] /= counts[label]
        
    return centroids

# Lấy danh sách các tâm cụm 10D
centroids = get_digit_centroids(model, test_loader)

# --- CÁCH DÙNG TRÊN RTX 4050 ---
# 1. Vẽ bản đồ
plot_latent_space(model, test_loader, latent_dim=32)

# 2. Thử biến hình từ 2 vector 10 chiều ngẫu nhiên
z_9 = centroids[9].to(device)
z_1 = centroids[1].to(device)

print("Đang thực hiện ảo thuật biến 9 thành 1...")
interpolate(model, z_9, z_1, steps=12)
def test_denoising(model, loader, noise_factor=0.5):
    model.eval()
    with torch.no_grad():
        # Lấy một batch ảnh thật
        data, _ = next(iter(loader))
        data = data.to(device)
        
        # 1. Thêm nhiễu Gauss ngẫu nhiên
        noisy_data = data + noise_factor * torch.randn_like(data)
        # Ép về khoảng [0, 1] để hợp lệ
        noisy_data = torch.clamp(noisy_data, 0., 1.)
        
        # 2. Cho qua VAE để khử nhiễu
        recon_data, _, _ = model(noisy_data)
        
        # 3. Vẽ kết quả
        n = 8 # Số lượng ảnh muốn xem
        plt.figure(figsize=(20, 6))
        for i in range(n):
            # Ảnh gốc
            ax = plt.subplot(3, n, i + 1)
            plt.imshow(data[i].cpu().numpy().squeeze(), cmap='gray')
            plt.title("Gốc")
            plt.axis('off')
            
            # Ảnh nhiễu (Đầu vào)
            ax = plt.subplot(3, n, i + 1 + n)
            plt.imshow(noisy_data[i].cpu().numpy().squeeze(), cmap='gray')
            plt.title("Nhiễu")
            plt.axis('off')
            
            # Ảnh đã khử nhiễu (Đầu ra VAE)
            ax = plt.subplot(3, n, i + 1 + 2*n)
            plt.imshow(recon_data[i].cpu().numpy().squeeze(), cmap='gray')
            plt.title("Khử nhiễu")
            plt.axis('off')
        plt.show()

# Test thử với nhiễu mạnh (noise_factor=0.6)
test_denoising(model, test_loader, noise_factor=0.2)
def attribute_arithmetic(model, centroids):
    model.eval()
    with torch.no_grad():
        # Giả sử chiều thứ 1 (index 0) trong 10D điều khiển độ béo/gầy
        # (Cái này Tú phải mò bằng t-SNE hoặc Latent Traversal để biết chính xác)
        
        # Lấy tâm cụm của số 8 (để làm gốc)
        z_8 = centroids[8].to(device)
        
        # Tạo một dải biến đổi CHỈ TRÊN MỘT CHIỀU duy nhất (ví dụ chiều thứ 2)
        steps = 10
        change = torch.linspace(-3, 3, steps).to(device)
        
        z_manipulated = []
        for c in change:
            z_new = z_8.clone()
            z_new[6] += c # Chỉ cộng vào chiều index 1
            z_manipulated.append(z_new)
            
        z_tensor = torch.stack(z_manipulated)
        
        # Decoder và vẽ ảnh
        z_projected = model.decoder_input(z_tensor)
        z_reshaped = z_projected.view(-1, 32, 7, 7)
        samples = model.decoder(z_reshaped).cpu().numpy().reshape(-1, 28, 28)
        
        plt.figure(figsize=(15, 3))
        for i in range(steps):
            plt.subplot(1, steps, i+1)
            plt.imshow(samples[i], cmap='viridis')
            plt.axis('off')
            plt.title(f"z[1]={change[i]:.1f}")
        plt.suptitle("Phẫu thuật đặc trưng số 8 (thay đổi 1 chiều)")
        plt.show()
attribute_arithmetic(model, centroids)
def pure_generation(model, latent_dim=32, n_samples=16):
    model.eval()
    with torch.no_grad():
        # Bốc ngẫu nhiên n_samples điểm từ N(0, 1) trong không gian 10D
        z_random = torch.randn(n_samples, latent_dim).to(device)
        
        # Cho qua Decoder để "tưởng tượng"
        z_projected = model.decoder_input(z_random)
        z_reshaped = z_projected.view(-1, 32, 7, 7)
        samples = model.decoder(z_reshaped).cpu().numpy().reshape(-1, 28, 28)
        
        # Vẽ kết quả thành lưới 4x4
        plt.figure(figsize=(8, 8))
        for i in range(n_samples):
            plt.subplot(4, 4, i+1)
            plt.imshow(samples[i], cmap='plasma')
            plt.axis('off')
        plt.suptitle("VAE 'mơ' ra những con số chưa từng tồn tại")
        plt.show()

pure_generation(model, latent_dim=32)
