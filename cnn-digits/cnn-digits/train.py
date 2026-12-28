import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

X, y = load_digits(return_X_y=True)   # 8x8 images of digits 0-9
X = X.reshape(-1, 1, 8, 8) / 16.0     # (samples, channels, height, width)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

def to_tensors(X, y):
  X = torch.tensor(X, dtype=torch.float32)
  y = torch.tensor(y, dtype=torch.long)
  return X, y

X_train, y_train = to_tensors(X_train, y_train)
X_val, y_val = to_tensors(X_val, y_val)
X_test, y_test = to_tensors(X_test, y_test)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

class CNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
    self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
    self.pool = nn.MaxPool2d(2)
    self.fc1 = nn.Linear(32 * 2 * 2, 64)
    self.out = nn.Linear(64, 10)
    self.relu = nn.ReLU()
    self.dropout = nn.Dropout(0.3)

  def forward(self, x):
    x = self.pool(self.relu(self.conv1(x)))   # 16 x 4 x 4
    x = self.pool(self.relu(self.conv2(x)))   # 32 x 2 x 2
    x = torch.flatten(x, 1)
    x = self.dropout(self.relu(self.fc1(x)))
    return self.out(x)

cnn = CNN()

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001, weight_decay=1e-4)

best_loss = float("inf")
best_weights = None
patience, wait = 10, 0

for epoch in range(200):
  cnn.train()
  for xb, yb in train_loader:
    loss = loss_fn(cnn(xb), yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  cnn.eval()
  with torch.no_grad():
    val_loss = loss_fn(cnn(X_val), y_val).item()
  if (epoch + 1) % 10 == 0:
    print(f"epoch {epoch+1}, val loss {val_loss:.4f}")
  if val_loss < best_loss:
    best_loss = val_loss
    best_weights = copy.deepcopy(cnn.state_dict())
    wait = 0
  else:
    wait += 1
    if wait == patience:
      print(f"stopped at epoch {epoch+1}")
      break

cnn.load_state_dict(best_weights)
cnn.eval()
with torch.no_grad():
  preds = cnn(X_test).argmax(dim=1)

accuracy = accuracy_score(y_test.numpy(), preds.numpy())
print(f"test accuracy: {accuracy:.4f}")

# ---- predict one test image ----
index = 7   # try any number from 0 to len(X_test) - 1

image = X_test[index]
actual = y_test[index].item()

with torch.no_grad():
  probs = torch.softmax(cnn(image.unsqueeze(0)), dim=1)[0]
pred = probs.argmax().item()

plt.bar(range(10), probs.numpy())
plt.xticks(range(10))
plt.xlabel("digit")
plt.ylabel("probability")
plt.title(f"actual: {actual}, predicted: {pred}")
plt.show()
