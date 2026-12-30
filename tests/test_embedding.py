import unittest

import numpy as np

from lego.embedding import Embedding
from tests.gradcheck import check_layer


class EmbeddingTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.layer = Embedding(7, 5, 4, self.rng, np.float64)

    def test_output_is_token_plus_position(self):
        out = self.layer.forward(np.array([[3, 3, 1]]))
        self.assertEqual(out.shape, (1, 3, 4))
        np.testing.assert_allclose(
            out[0, 1], self.layer.token.value[3] + self.layer.position.value[1])

    def test_same_word_differs_by_position(self):
        out = self.layer.forward(np.array([[3, 3]]))
        self.assertFalse(np.allclose(out[0, 0], out[0, 1]))

    def test_gradients_with_repeated_words(self):
        check_layer(self, self.layer, np.array([[1, 1, 2], [6, 1, 0]]), self.rng)

    def test_too_long_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            self.layer.forward(np.zeros((1, 6), dtype=int))


if __name__ == "__main__":
    unittest.main()
