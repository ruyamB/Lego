# Lego

A tiny GPT-style transformer that predicts the next word, built one brick at a
time in plain Python and NumPy. No deep learning framework: every layer, its
backward pass and the optimizer are written by hand.

## Architecture

```
word ids
  -> token embedding + position embedding
  -> [ causal multi-head attention -> add residual -> layer norm
       -> feed forward (ReLU)      -> add residual -> layer norm ]  x N blocks
  -> linear -> softmax -> next-word probabilities
```

## Roadmap

- [x] Data and word tokenizer
- [x] Token and position embeddings
- [x] Softmax and ReLU
- [x] Causal multi-head attention
- [x] Layer norm
- [x] Feed forward
- [x] Transformer block
- [x] Full model and loss
- [x] Adam and training loop
- [x] Next-word predictor

## Setup

Requires Python 3.11 or newer.

```
pip install -r requirements.txt
```

## Train

```
python train.py
```

Downloads Tiny Shakespeare on the first run and saves the best weights to
`checkpoints/lego.npz`. The default 5,000 steps take about 10 minutes on
a 6-core desktop CPU.

Results on the held-out last 10% of the text:

| Predictor | Loss | Top-1 | Top-5 |
|---|---|---|---|
| Word frequencies only | 5.673 | 8.9% | 23.1% |
| Lego, untrained | 8.540 | 0.2% | 0.3% |
| Lego, 2,000 steps | 4.694 | 17.2% | 36.5% |
| Lego, 5,000 steps (default) | 4.695 | 17.7% | 38.4% |

Accuracy ignores words outside the 5,000-word vocabulary. Punctuation counts as
a word here.

## Predict

After training:

```
> python predict.py "to be or not to"
  be               12.1%
  the               4.6%
  do                2.7%
  him               2.1%
  die               2.0%
```

Run it without a phrase to type several in a row. The model sees the last 32
words, and `<unk>` and punctuation are left out of the guesses. It has learned
short-range patterns from about 1 MB of Shakespeare, not real understanding.

## Tests

```
python -m unittest discover -s tests
```
