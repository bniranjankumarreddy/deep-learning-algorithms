# In Colab first run: !pip install datasets
import re
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MAX_LEN = 60

# 1. Import dataset
data = load_dataset("fancyzhx/ag_news")
split = data["train"].train_test_split(test_size=0.1, seed=42)
train_data, val_data, test_data = split["train"], split["test"], data["test"]
print(train_data[0])


# 2. Preprocessing
def split_words(text):
    return re.findall(r"\w+(?:'\w+)?|[^\w\s]", text.lower())


counts = Counter(w for text in train_data["text"] for w in split_words(text))
vocab = {"<pad>": 0, "<unk>": 1}
for word, count in counts.most_common(30000):
    vocab[word] = len(vocab)


def to_numbers(text):
    ids = [vocab.get(w, 1) for w in split_words(text)][:MAX_LEN]
    return torch.tensor(ids or [1])


def make_batch(rows):
    texts = pad_sequence([to_numbers(r["text"]) for r in rows], batch_first=True)
    labels = torch.tensor([r["label"] for r in rows])
    return texts, labels


train_loader = DataLoader(train_data, batch_size=64, shuffle=True, collate_fn=make_batch)
val_loader = DataLoader(val_data, batch_size=64, collate_fn=make_batch)
test_loader = DataLoader(test_data, batch_size=64, collate_fn=make_batch)


# 3. Model: Embedding -> Attention -> Linear
class AttentionClassifier(nn.Module):
    def __init__(self, size=128):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), size, padding_idx=0)
        self.score = nn.Sequential(nn.Linear(size, size), nn.Tanh(), nn.Linear(size, 1))
        self.output = nn.Linear(size, 4)

    def forward(self, x):
        h = self.embedding(x)                               # [batch, words, size]
        score = self.score(h).squeeze(-1)                   # one score per word
        score = score.masked_fill(x == 0, -1e9)             # ignore padding
        weights = torch.softmax(score, dim=1)
        context = (weights.unsqueeze(-1) * h).sum(dim=1)    # weighted sum of words
        return self.output(context), weights


model = AttentionClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_function = nn.CrossEntropyLoss()


# 4. Training and evaluation
def accuracy(loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x)[0].argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


for epoch in range(5):
    model.train()
    total_loss = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = loss_function(model(x)[0], y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"epoch {epoch+1} | loss {total_loss/len(train_loader):.3f} | val acc {accuracy(val_loader):.3f}")

print("test accuracy:", accuracy(test_loader))
torch.save({"model": model.state_dict(), "vocab": vocab}, "attention_text.pt")


# Load: restore the vocabulary first, then build the model and fill in the weights
saved = torch.load("attention_text.pt", map_location=device)
vocab = saved["vocab"]
model = AttentionClassifier().to(device)
model.load_state_dict(saved["model"])
model.eval()
print("Model loaded")


# 5. Manual testing
def predict(text):
    model.eval()
    x = to_numbers(text).unsqueeze(0).to(device)
    with torch.no_grad():
        output, weights = model(x)
    words = split_words(text)[:MAX_LEN]
    top = sorted(zip(words, weights[0].tolist()), key=lambda p: -p[1])[:3]
    print("Category:", NAMES[output.argmax(1).item()])
    print("Top words:", [(w, round(s, 2)) for w, s in top])


while True:
    text = input("News text (q to quit): ")
    if text == "q":
        break
    predict(text)
