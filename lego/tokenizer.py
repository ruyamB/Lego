"""Word-level tokenizer: text <-> integer ids."""

import re
from collections import Counter

UNK = "<unk>"

# A word (inner apostrophes allowed, as in "o'er"), a number, or one punctuation mark.
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)*|\d+|[^\w\s]")


def split_words(text):
    """Lowercase the text and split it into words and punctuation marks."""
    return _TOKEN.findall(text.lower())


class WordTokenizer:
    """Maps each known word to an id. Id 0 stands for every unknown word."""

    def __init__(self, words):
        self.words = list(words)
        if not self.words or self.words[0] != UNK:
            raise ValueError(f"the first vocabulary entry must be {UNK}")
        self.ids = {word: i for i, word in enumerate(self.words)}
        if len(self.ids) != len(self.words):
            raise ValueError("vocabulary contains duplicate words")

    @classmethod
    def from_text(cls, text, max_vocab):
        """Build a vocabulary from the most frequent words in the text."""
        if max_vocab < 2:
            raise ValueError("max_vocab must be at least 2")
        counts = Counter(split_words(text))
        # Ties are broken alphabetically so the same text always gives the same ids.
        ranked = sorted(counts, key=lambda word: (-counts[word], word))
        return cls([UNK] + ranked[: max_vocab - 1])

    def __len__(self):
        return len(self.words)

    def encode(self, text):
        return [self.ids.get(word, 0) for word in split_words(text)]

    def unknown_words(self, text):
        return [word for word in split_words(text) if word not in self.ids]

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)
