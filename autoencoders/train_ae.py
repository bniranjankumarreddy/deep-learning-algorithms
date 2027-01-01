import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

to_tensor = transforms.ToTensor()
train_loader = DataLoader(datasets.MNIST("data", train=True, download=True, transform=to_tensor),
                          batch_size=128, shuffle=True)
test_loader = DataLoader(datasets.MNIST("data", train=False, download=True, transform=to_tensor),
                         batch_size=128)


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 32))
        self.decoder = nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x.flatten(1))).view(-1, 1, 28, 28)


model = AutoEncoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_function = nn.MSELoss()

for epoch in range(10):
    model.train()
    total = 0
    for x, _ in train_loader:
        x = x.to(device)
        loss = loss_function(model(x), x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    print(f"AE epoch {epoch+1} | loss {total/len(train_loader):.4f}")

torch.save(model.state_dict(), "autoencoder.pt")
model.load_state_dict(torch.load("autoencoder.pt", map_location=device))
model.eval()

with torch.no_grad():
    x = next(iter(test_loader))[0][:8].to(device)
    images = torch.cat([x, model(x)]).cpu()

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for ax, img in zip(axes.flat, images):
    ax.imshow(img[0], cmap="gray")
    ax.axis("off")
plt.savefig("ae_results.png", bbox_inches="tight")
plt.show()
