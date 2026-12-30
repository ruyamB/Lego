"""Predict the next word.

    python predict.py "to be or not to"
    python predict.py                      (type phrases one at a time)
"""

import argparse
from pathlib import Path

import numpy as np

from lego import checkpoint
from lego.functional import softmax


def next_words(model, tokenizer, text, count=5):
    """Return the most likely next words with their probabilities.

    <unk> and punctuation are not words, so they are ruled out and the
    remaining probabilities add up to 1.
    """
    ids = tokenizer.encode(text)[-model.config.context :]
    if not ids:
        raise ValueError("type at least one word")
    scores = model.forward(np.array([ids]))[0, -1]
    is_word = np.array([word[0].isalpha() for word in tokenizer.words])
    probs = softmax(np.where(is_word, scores, -np.inf))
    best = np.argsort(-probs)[:count]
    return [(tokenizer.words[i], float(probs[i])) for i in best]


def show(model, tokenizer, text, count):
    unknown = [w for w in dict.fromkeys(tokenizer.unknown_words(text))]
    if unknown:
        print(f"  (not in the vocabulary: {', '.join(unknown)})")
    for word, prob in next_words(model, tokenizer, text, count):
        print(f"  {word:<16}{prob:6.1%}")


def main():
    parser = argparse.ArgumentParser(description="Predict the next word.")
    parser.add_argument("text", nargs="?")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--model", default="checkpoints/lego.npz")
    args = parser.parse_args()

    if not Path(args.model).exists():
        parser.error(f"{args.model} not found. Run python train.py first.")
    model, tokenizer = checkpoint.load(args.model)

    if args.text is not None:
        if not args.text.strip():
            parser.error("type at least one word")
        show(model, tokenizer, args.text, args.top)
        return
    while text := input("text (empty to quit): ").strip():
        show(model, tokenizer, text, args.top)


if __name__ == "__main__":
    main()
