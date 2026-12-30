import unittest

from lego.tokenizer import UNK, WordTokenizer, split_words


class TokenizerTest(unittest.TestCase):
    def test_splits_words_and_punctuation(self):
        self.assertEqual(split_words("Look, he's o'er THERE!"),
                         ["look", ",", "he's", "o'er", "there", "!"])

    def test_known_words_survive_round_trip(self):
        tok = WordTokenizer.from_text("the cat saw the dog", max_vocab=10)
        self.assertEqual(tok.decode(tok.encode("the dog saw the cat")), "the dog saw the cat")

    def test_unknown_word_becomes_unk(self):
        tok = WordTokenizer.from_text("the cat", max_vocab=10)
        self.assertEqual(tok.encode("zebra"), [0])
        self.assertEqual(tok.decode([0]), UNK)

    def test_vocabulary_keeps_most_frequent_words(self):
        tok = WordTokenizer.from_text("a a a b b c", max_vocab=3)
        self.assertEqual(tok.words, [UNK, "a", "b"])


if __name__ == "__main__":
    unittest.main()
