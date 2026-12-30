import math
import unittest

import numpy as np

from lego.attention import CausalMultiHeadAttention
from lego.dropout import Dropout
from lego.linear import Linear
from tests.gradcheck import check_layer


def scale_up(layer, factor=25):
    """Undo the tiny initial weights so attention is far from uniform."""
    for parameter in layer.parameters().values():
        parameter.value *= factor


class LinearTest(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(0)
        check_layer(self, Linear(4, 3, rng, np.float64), rng.normal(size=(2, 5, 4)), rng)


class DropoutTest(unittest.TestCase):
    def test_off_outside_training(self):
        x = np.ones((3, 3))
        self.assertIs(Dropout(0.5, np.random.default_rng(0)).forward(x), x)

    def test_keeps_the_average_and_reuses_the_mask(self):
        layer = Dropout(0.1, np.random.default_rng(0))
        x = np.ones((400, 400))
        out = layer.forward(x, training=True)
        self.assertAlmostEqual((out == 0).mean(), 0.1, places=2)
        self.assertAlmostEqual(out.mean(), 1.0, places=2)
        np.testing.assert_array_equal(layer.backward(x), out)


class AttentionTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.layer = CausalMultiHeadAttention(6, 2, 5, self.rng, dtype=np.float64)
        scale_up(self.layer)
        self.x = self.rng.normal(size=(2, 4, 6))

    def test_matches_the_formula_written_with_loops(self):
        q, k, v = (self.x @ part.weight.value + part.bias.value
                   for part in (self.layer.query, self.layer.key, self.layer.value))
        joined = np.zeros_like(self.x)
        for b in range(2):
            for head in (slice(0, 3), slice(3, 6)):
                for t in range(4):
                    scores = [q[b, t, head] @ k[b, s, head] / math.sqrt(3) for s in range(t + 1)]
                    total = sum(math.exp(s) for s in scores)
                    for s, score in enumerate(scores):
                        joined[b, t, head] += math.exp(score) / total * v[b, s, head]
        out = self.layer.output
        np.testing.assert_allclose(self.layer.forward(self.x),
                                   joined @ out.weight.value + out.bias.value)

    def test_later_words_never_change_earlier_outputs(self):
        before = self.layer.forward(self.x)
        changed = self.x.copy()
        changed[:, 2:] += 10
        after = self.layer.forward(changed)
        np.testing.assert_array_equal(before[:, :2], after[:, :2])
        self.assertFalse(np.allclose(before[:, 2:], after[:, 2:]))

    def test_gradients(self):
        check_layer(self, self.layer, self.x, self.rng)

    def test_width_must_divide_into_heads(self):
        with self.assertRaises(ValueError):
            CausalMultiHeadAttention(6, 4, 5, self.rng)


if __name__ == "__main__":
    unittest.main()
