"""Train both models, compare them and save everything."""
import json
import os
import time
import matplotlib.pyplot as plt
import torch
from src.config import DEVICE, SEED
from src.data import build_vocabulary, load_text, text_to_token_ids
from src.engine import estimate_loss, generate, save_model, train
from src.models import MODELS


def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    text = load_text()
    character_to_id, id_to_character = build_vocabulary(text)
    data = torch.tensor(text_to_token_ids(text, character_to_id), device=DEVICE)
    a, b = int(0.8 * len(data)), int(0.9 * len(data))
    train_data, validation_data, test_data = data[:a], data[a:b], data[b:]

    results = {}
    for name, model_class in MODELS.items():
        print(f"\n===== {name.upper()} =====")
        torch.manual_seed(SEED)
        model = model_class(len(character_to_id)).to(DEVICE)
        start = time.time()
        steps, losses = train(model, train_data, validation_data)
        seconds = time.time() - start
        torch.manual_seed(0)                       # same test chunks for both
        test_loss = estimate_loss(model, test_data, batches=100)
        save_model(model, character_to_id, f"checkpoints/{name}_model.pt")
        results[name] = {
            "test_loss": test_loss,
            "perplexity": torch.exp(torch.tensor(test_loss)).item(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": seconds,
        }
        print(generate(model, "Title:", character_to_id, id_to_character))
        plt.plot(steps, losses, label=name.upper())

    print(json.dumps(results, indent=2))
    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    plt.xlabel("training step")
    plt.ylabel("validation loss")
    plt.title("RNN vs LSTM")
    plt.legend()
    plt.savefig("results/rnn_vs_lstm.png", dpi=150)


if __name__ == "__main__":
    main()
