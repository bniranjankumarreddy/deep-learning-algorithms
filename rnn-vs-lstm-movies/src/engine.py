"""Training, evaluation, generation and checkpoints."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import DEVICE, LEARNING_RATE, TRAINING_STEPS
from .data import get_random_batch, text_to_token_ids, token_ids_to_text


def compute_loss(model, inputs, answers):
    output, _ = model(inputs)
    B, T, V = output.shape
    output = output.reshape(B * T, V)
    answers = answers.reshape(B * T)
    return F.cross_entropy(output, answers)

@torch.no_grad()
def estimate_loss(model, data, batches=20):
    model.eval()
    total_loss = 0.0
    for _ in range(batches):
        inputs, answers = get_random_batch(data)
        loss = compute_loss(model, inputs, answers)
        total_loss += loss.item()
    model.train()
    return total_loss / batches

def train(model, train_data, validation_data):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    steps = []
    losses = []
    best_loss, best_weights = float("inf"), None
    for step in range(TRAINING_STEPS + 1):
        inputs, answers = get_random_batch(train_data)
        loss = compute_loss(model, inputs, answers)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 250 == 0:
            validation_loss = estimate_loss(model, validation_data)
            steps.append(step)
            losses.append(validation_loss)
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_weights = copy.deepcopy(model.state_dict())
            print(f"step {step:5d} | train {loss.item():.3f} | validation {validation_loss:.3f}")
    model.load_state_dict(best_weights)     # keep the best validation model
    return steps, losses


@torch.no_grad()
def generate(model, prompt, character_to_id, id_to_character, new_characters=300):
    model.eval()
    ids = text_to_token_ids(prompt, character_to_id)
    input_tensor = torch.tensor([ids], device=DEVICE)
    output, hidden = model(input_tensor)
    for _ in range(new_characters):
        logits = output[:, -1, :] / 0.8
        probabilities = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probabilities, num_samples=1)
        ids.append(next_id.item())
        output, hidden = model(next_id, hidden)
    return token_ids_to_text(ids, id_to_character)


def save_model(model, character_to_id, filename):
    torch.save({"weights": model.state_dict(), "character_to_id": character_to_id}, filename)

def load_model(model_class, filename):
    saved = torch.load(filename, map_location=DEVICE)
    character_to_id = saved["character_to_id"]
    id_to_character = {i: ch for ch, i in character_to_id.items()}
    model = model_class(len(character_to_id)).to(DEVICE)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, character_to_id, id_to_character
