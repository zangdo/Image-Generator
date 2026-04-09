import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# 1. Cấu hình & Data
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
transform = transforms.ToTensor()
train_loader = DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), batch_size=batch_size, shuffle=False)

# 2. Định nghĩa VAE (Dùng MLP đơn giản để Tú dễ debug)
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 400),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(400, 2)
        self.fc_logvar = nn.Linear(400, 2)
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

model = VAE().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Hàm Loss (BCE + KLD)
def loss_function(recon_x, x, mu, logvar):
    BCE = nn.functional.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# Train khoảng 10-20 epochs là đủ để thấy kết quả
print("Đang huấn luyện... Tú đợi tí nhé!")
model.train()
for epoch in range(1, 11):
    train_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data)
        loss = loss_function(recon_batch, data, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
    print(f'Epoch {epoch}, Loss: {train_loss / len(train_loader.dataset):.4f}')
def plot_latent_space(model, loader):
    model.eval()
    z_mu, labels = [], []
    with torch.no_grad():
        for data, y in loader:
            mu, _ = model.encode(data.to(device).view(-1, 784))
            z_mu.append(mu.cpu().numpy())
            labels.append(y.numpy())
    
    z_mu = np.concatenate(z_mu, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(z_mu[:, 0], z_mu[:, 1], c=labels, cmap='tab10', alpha=0.6, s=10)
    plt.colorbar()
    plt.title("Bản đồ 2D của các chữ số (Latent Space)")
    plt.show()

plot_latent_space(model, test_loader)
def interpolate(model, z1, z2, steps=10):
    model.eval()
    with torch.no_grad():
        # Tạo dãy z từ z1 đến z2
        alphas = np.linspace(0, 1, steps)
        z_list = []
        for a in alphas:
            z_interp = z1 * (1 - a) + z2 * a
            z_list.append(z_interp)
        
        z_tensor = torch.stack(z_list).to(device)
        samples = model.decoder(z_tensor).cpu().numpy().reshape(-1, 28, 28)
        
        plt.figure(figsize=(15, 3))
        for i in range(steps):
            plt.subplot(1, steps, i+1)
            plt.imshow(samples[i], cmap='gray')
            plt.axis('off')
        plt.show()

# Thử lấy 2 điểm ngẫu nhiên trong vùng [-2, 2] hoặc lấy từ 2 ảnh thật
z_start = torch.tensor([-1.5, 1.5], dtype=torch.float)
z_end = torch.tensor([1.5, -1.5], dtype=torch.float)
interpolate(model, z_start, z_end)
