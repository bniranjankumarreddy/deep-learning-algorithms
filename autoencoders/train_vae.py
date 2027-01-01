import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
LATENT, EPOCHS, WARMUP = 20, 30, 10

to_tensor = transforms.ToTensor()
train_loader = DataLoader(datasets.MNIST("data", train=True, download=True, transform=to_tensor),
                          batch_size=128, shuffle=True)
test_loader = DataLoader(datasets.MNIST("data", train=False, download=True, transform=to_tensor),
                         batch_size=128)


# Convolutions keep the 2D shape of the image, so strokes come out cleaner
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1), nn.ReLU(),    # 28 -> 14
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),   # 14 -> 7
            nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.ReLU()
        )
        self.to_mean = nn.Linear(256, LATENT)
        self.to_logvar = nn.Linear(256, LATENT)
        self.decoder = nn.Sequential(
            nn.Linear(LATENT, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1)              # 14 -> 28
        )

    def forward(self, x):
        h = self.encoder(x)
        mean, logvar = self.to_mean(h), self.to_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mean + std * torch.randn_like(std) if self.training else mean
        return self.decoder(z), mean, logvar             # decoder gives logits


def vae_loss(logits, x, mean, logvar, beta):
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mean**2 - logvar.exp()) / len(x)
    return recon + beta * kl


model = VAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1, EPOCHS + 1):
    beta = min(1.0, epoch / WARMUP)        # KL warm-up: learn to rebuild first
    model.train()
    total = 0
    for x, _ in train_loader:
        x = x.to(device)
        logits, mean, logvar = model(x)
        loss = vae_loss(logits, x, mean, logvar, beta)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    print(f"VAE epoch {epoch} | beta {beta:.1f} | loss {total/len(train_loader):.2f}")

torch.save(model.state_dict(), "vae.pt")
model.load_state_dict(torch.load("vae.pt", map_location=device))
model.eval()

with torch.no_grad():
    x = next(iter(test_loader))[0][:8].to(device)
    rebuilt = torch.sigmoid(model(x)[0])
    new = torch.sigmoid(model.decoder(torch.randn(8, LATENT, device=device)))
    images = torch.cat([x, rebuilt, new]).cpu()

fig, axes = plt.subplots(3, 8, figsize=(12, 5))
for ax, img in zip(axes.flat, images):
    ax.imshow(img[0], cmap="gray")
    ax.axis("off")
plt.savefig("vae_results.png", bbox_inches="tight")
plt.show()
