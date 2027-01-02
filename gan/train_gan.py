import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
NOISE, EPOCHS = 100, 20

# 1. Dataset: scale pixels to [-1, 1] to match the generator's Tanh
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
data = datasets.MNIST("data", train=True, download=True, transform=transform)
loader = DataLoader(data, batch_size=128, shuffle=True, drop_last=True)


# 2. Generator: random noise -> fake image
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(NOISE, 128, 7, 1, 0, bias=False),      # 1 -> 7
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),         # 7 -> 14
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh(),            # 14 -> 28
        )

    def forward(self, z):
        return self.net(z)


# 3. Discriminator: image -> real or fake score
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2),             # 28 -> 14
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),                  # 14 -> 7
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(128 * 7 * 7, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


G, D = Generator().to(device), Discriminator().to(device)
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
loss_function = nn.BCEWithLogitsLoss()

# 4. Training: the two networks take turns
for epoch in range(EPOCHS):
    total_d, total_g = 0, 0
    for real, _ in loader:
        real = real.to(device)
        ones = torch.ones(len(real), device=device)
        zeros = torch.zeros(len(real), device=device)

        # Step A: train D to say real = 1, fake = 0
        fake = G(torch.randn(len(real), NOISE, 1, 1, device=device))
        d_loss = loss_function(D(real), ones) + loss_function(D(fake.detach()), zeros)
        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        # Step B: train G to make D say 1 for fakes
        g_loss = loss_function(D(fake), ones)
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()

        total_d += d_loss.item()
        total_g += g_loss.item()
    print(f"epoch {epoch+1} | D loss {total_d/len(loader):.3f} | G loss {total_g/len(loader):.3f}")

# 5. Save and load
torch.save(G.state_dict(), "generator.pt")
torch.save(D.state_dict(), "discriminator.pt")
G = Generator().to(device)
G.load_state_dict(torch.load("generator.pt", map_location=device))
G.eval()

# 6. Generate new digits
with torch.no_grad():
    images = G(torch.randn(32, NOISE, 1, 1, device=device)).cpu()

fig, axes = plt.subplots(4, 8, figsize=(12, 6))
for ax, img in zip(axes.flat, images):
    ax.imshow(img[0], cmap="gray")
    ax.axis("off")
plt.savefig("gan_results.png", bbox_inches="tight")
plt.show()
