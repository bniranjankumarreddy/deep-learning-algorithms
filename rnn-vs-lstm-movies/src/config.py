"""All settings in one place."""
import torch

DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
SEED           = 42
BATCH_SIZE     = 64
CONTEXT_LENGTH = 100
EMBEDDING_SIZE = 64
HIDDEN_SIZE    = 256
LEARNING_RATE  = 0.002
TRAINING_STEPS = 3000
