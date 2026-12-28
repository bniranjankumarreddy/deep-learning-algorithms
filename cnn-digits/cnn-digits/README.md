# Handwritten Digit Classification with a CNN (PyTorch)

A small convolutional network that recognises digits 0-9, using the 8x8 digits
dataset from scikit-learn (1797 images). No separate download is needed.

## Model
Conv(16) -> ReLU -> Pool -> Conv(32) -> ReLU -> Pool -> Linear(64) -> Linear(10)

- Loss: CrossEntropyLoss
- Optimizer: Adam (lr 0.001, weight decay 1e-4)
- Split: 60% train, 20% validation, 20% test
- Early stopping on validation loss (patience 10)

## Run
```
pip install -r requirements.txt
python train.py
```
The script ends with a bar chart of class probabilities for one test image.
Change `index` to try another.

## Output
No random seed is set for PyTorch, so numbers vary a little between runs.
```
epoch 10, val loss 0.1812
epoch 20, val loss 0.0957
epoch 30, val loss 0.0695
epoch 40, val loss 0.0637
stopped at epoch 48
test accuracy: 0.9833
```
