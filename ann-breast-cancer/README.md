# Breast Cancer Classification with an ANN (PyTorch)

A small neural network that predicts whether a tumour is malignant or benign,
using the breast cancer dataset from scikit-learn (569 samples, 30 features).

## Model
30 -> 64 -> 32 -> 1, with ReLU and dropout (0.3)

- Loss: BCEWithLogitsLoss
- Optimizer: Adam (lr 0.001, weight decay 1e-4)
- Split: 60% train, 20% validation, 20% test
- Early stopping on validation loss (patience 10)

## Run
```
pip install -r requirements.txt
python train.py
```

## Result
Test accuracy: 0.9825 (one run, seed 42, 114 test samples)

This is a learning project, not a medical tool.
