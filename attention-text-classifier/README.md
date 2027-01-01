# Attention Text Classifier

News classification with an attention layer in PyTorch, without an encoder-decoder (seq2seq) setup.
Each article is classified as **World, Sports, Business or Sci/Tech**.

## Architecture

```
text -> words -> token IDs -> embedding -> attention -> linear -> 4 classes
```

Attention gives each word a score, turns the scores into weights with softmax,
and takes the weighted sum of the word embeddings. Word order is not used.

## Dataset

[AG News](https://huggingface.co/datasets/fancyzhx/ag_news): 120,000 training and 7,600 test articles.
10% of the training set is held out for validation.

## Settings

| Setting | Value |
|---|---|
| Embedding size | 128 |
| Vocabulary | up to 30,000 words + `<pad>`, `<unk>` |
| Max words per article | 60 |
| Batch size | 64 |
| Optimizer | Adam, lr 0.001 |
| Epochs | 5 |

## How to run

```bash
pip install -r requirements.txt
python attention_text.py
```

The script trains, evaluates, saves `attention_text.pt`, loads it back and then asks for your own text.

## Output

_Paste the output of your own run here._

```
(training loss, validation accuracy, test accuracy and sample predictions)
```
