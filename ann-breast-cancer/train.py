import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

torch.manual_seed(42)  # same result on every run

X, y = load_breast_cancer(return_X_y=True)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
scaler = StandardScaler().fit(X_train)

def to_tensors(X, y):
  X = torch.tensor(scaler.transform(X), dtype=torch.float32)
  y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
  return X, y

X_train, y_train = to_tensors(X_train, y_train)
X_val, y_val = to_tensors(X_val, y_val)
X_test, y_test = to_tensors(X_test, y_test)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

class ANN(nn.Module):
  def __init__(self, in_features):
    super().__init__()
    self.fc1 = nn.Linear(in_features, 64)
    self.fc2 = nn.Linear(64, 32)
    self.out = nn.Linear(32, 1)
    self.relu = nn.ReLU()
    self.dropout = nn.Dropout(0.3)

  def forward(self, x):
    x = self.dropout(self.relu(self.fc1(x)))
    x = self.dropout(self.relu(self.fc2(x)))
    return self.out(x)

ann = ANN(X_train.shape[1])

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(ann.parameters(), lr=0.001, weight_decay=1e-4)

best_loss = float("inf")
best_weights = None
patience, wait = 10, 0

for epoch in range(200):
  ann.train()
  for xb, yb in train_loader:
    loss = loss_fn(ann(xb), yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  ann.eval()
  with torch.no_grad():
    val_loss = loss_fn(ann(X_val), y_val).item()
  if (epoch + 1) % 10 == 0:
    print(f"epoch {epoch+1}, val loss {val_loss:.4f}")
  if val_loss < best_loss:
    best_loss = val_loss
    best_weights = copy.deepcopy(ann.state_dict())
    wait = 0
  else:
    wait += 1
    if wait == patience:
      print(f"stopped at epoch {epoch+1}")
      break

ann.load_state_dict(best_weights)
ann.eval()
with torch.no_grad():
  preds = (ann(X_test) > 0).int()

accuracy = accuracy_score(y_test.numpy(), preds.numpy())
print(f"test accuracy: {accuracy:.4f}")
