"""Generate text from a saved model: python generate.py --model lstm"""
import argparse
from src.engine import generate, load_model
from src.models import MODELS

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=MODELS, default="lstm")
parser.add_argument("--prompt", default="Title:")
parser.add_argument("--length", type=int, default=300)
args = parser.parse_args()

model, stoi, itos = load_model(MODELS[args.model], f"checkpoints/{args.model}_model.pt")
print(generate(model, args.prompt, stoi, itos, args.length))
