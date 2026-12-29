"""Dataset loading, tokenization and batching."""
import json
import torch
from datasets import load_dataset
from .config import BATCH_SIZE, CONTEXT_LENGTH, DEVICE, SEED


def format_genres(value):
    try:    # genres may be stored as '[{"id": 28, "name": "Action"}, ...]'
        return ", ".join(g["name"] for g in json.loads(value)) or "General"
    except (TypeError, ValueError, KeyError):
        return value or "General"

def format_movie(row):
    title = row.get("title") or "Unknown"
    genres = format_genres(row.get("genres"))
    overview = row.get("overview") or ""
    return f"Title: {title}\nGenres: {genres}\nOverview: {overview}\n"

def load_text():
    dataset = load_dataset("AiresPucrs/tmdb-5000-movies", split="train").shuffle(seed=SEED)
    return "\n".join(format_movie(row) for row in dataset if row.get("overview"))


def build_vocabulary(text):
    unique_characters = sorted(set(text))
    character_to_id = {ch: i for i, ch in enumerate(unique_characters)}
    id_to_character = {i: ch for i, ch in enumerate(unique_characters)}
    return character_to_id, id_to_character

def text_to_token_ids(text, character_to_id):
    return [character_to_id[ch] for ch in text]

def token_ids_to_text(token_ids, id_to_character):
    return "".join(id_to_character[i] for i in token_ids)

def get_random_batch(data):
    starts = torch.randint(len(data) - CONTEXT_LENGTH - 1, (BATCH_SIZE,))
    inputs  = torch.stack([data[s     : s + CONTEXT_LENGTH]     for s in starts])
    answers = torch.stack([data[s + 1 : s + CONTEXT_LENGTH + 1] for s in starts])
    return inputs.to(DEVICE), answers.to(DEVICE)
