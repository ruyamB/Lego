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
- [ ] Full model and loss
- [ ] Adam and training loop
- [ ] Next-word predictor

## Setup

Requires Python 3.11 or newer.

```
pip install -r requirements.txt
```

## Tests

```
python -m unittest discover -s tests
```
