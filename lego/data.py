"""Tiny Shakespeare: download, split and batch."""

import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "input.txt"


def load_text(path=DEFAULT_PATH):
    """Return the training text, downloading it the first time."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
        # Write to a side file first so an interrupted run never leaves half a dataset.
        partial = path.with_suffix(".part")
        partial.write_bytes(content)
        partial.replace(path)
    return path.read_text(encoding="utf-8")


def split_text(text, train_fraction=0.9):
    """First part for training, the rest for validation."""
    cut = int(len(text) * train_fraction)
    return text[:cut], text[cut:]


def get_batch(ids, batch_size, context, rng):
    """Sample random windows. Each target is the word right after its input."""
    ids = np.asarray(ids)
    if len(ids) <= context:
        raise ValueError(f"need more than {context} tokens, got {len(ids)}")
    starts = rng.integers(0, len(ids) - context, size=batch_size)
    windows = ids[starts[:, None] + np.arange(context + 1)]
    return windows[:, :-1], windows[:, 1:]
