import unittest

import numpy as np

from lego.model import Config, Lego
from lego.tokenizer import WordTokenizer
from predict import next_words


class PredictTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = WordTokenizer.from_text("to be , or not to be ! that is", 20)
        config = Config(len(self.tokenizer), context=4, width=8, heads=2, hidden=16)
        self.model = Lego(config, np.random.default_rng(0))

    def test_only_real_words_and_probabilities_sum_to_one(self):
        guesses = next_words(self.model, self.tokenizer, "to be", count=6)
        self.assertEqual({w for w, _ in guesses}, {"to", "be", "or", "not", "that", "is"})
        self.assertAlmostEqual(sum(p for _, p in guesses), 1.0, places=5)
        self.assertEqual([p for _, p in guesses], sorted((p for _, p in guesses), reverse=True))

    def test_long_text_uses_the_latest_words(self):
        self.assertEqual(next_words(self.model, self.tokenizer, "that is that to be or not"),
                         next_words(self.model, self.tokenizer, "to be or not"))

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            next_words(self.model, self.tokenizer, "  ")

    def test_unknown_words_are_reported(self):
        self.assertEqual(self.tokenizer.unknown_words("to zebra"), ["zebra"])


if __name__ == "__main__":
    unittest.main()
