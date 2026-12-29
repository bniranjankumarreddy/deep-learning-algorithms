# RNN vs LSTM: character-level movie text generation

Compares a vanilla RNN and an LSTM trained to predict the next character of movie
titles, genres and overviews from the
[TMDB 5000 dataset](https://huggingface.co/datasets/AiresPucrs/tmdb-5000-movies).

## Setup

    pip install -r requirements.txt

## Usage

    python train.py                     # trains, compares and saves both models
    python generate.py --model lstm     # or --model rnn

Outputs: `results/metrics.json`, `results/rnn_vs_lstm.png`, `checkpoints/*.pt`.

## Method

- 80/10/10 split after shuffling the movies with a fixed seed
- Same embedding size, hidden size, optimizer and number of steps for both models
- The weights with the lowest validation loss are kept, checked every 250 steps
- At equal hidden size the LSTM has more parameters than the RNN

## Project structure

    src/config.py   settings
    src/data.py     loading, tokenization, batching
    src/models.py   RNN and LSTM
    src/engine.py   training, evaluation, generation, checkpoints
    train.py        run the comparison
    generate.py     sample from a saved model

## Results

| Model | Test loss | Perplexity | Parameters |
|-------|-----------|------------|------------|
| RNN   | TBD       | TBD        | TBD        |
| LSTM  | TBD       | TBD        | TBD        |
