import unittest

import numpy as np

from lego.feedforward import FeedForward
from tests.gradcheck import check_layer


class FeedForwardTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.layer = FeedForward(4, 16, self.rng, np.float64)
        for parameter in self.layer.parameters().values():
            parameter.value *= 25
        self.x = self.rng.normal(size=(2, 3, 4))

    def test_each_word_is_processed_alone(self):
        full = self.layer.forward(self.x)
        self.assertEqual(full.shape, self.x.shape)
        np.testing.assert_allclose(full[:, 1:2], self.layer.forward(self.x[:, 1:2]))

    def test_gradients(self):
        check_layer(self, self.layer, self.x, self.rng)


if __name__ == "__main__":
    unittest.main()
