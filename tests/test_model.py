import math
import unittest

import numpy as np

from lego.functional import softmax
from lego.loss import cross_entropy
from lego.model import Config, Lego
from tests.gradcheck import check_layer, numerical_grad


class LossTest(unittest.TestCase):
    def test_matches_definition(self):
        rng = np.random.default_rng(0)
        logits, targets = rng.normal(size=(2, 3, 5)), rng.integers(0, 5, size=(2, 3))
        picked = np.take_along_axis(softmax(logits), targets[..., None], axis=-1)
        self.assertAlmostEqual(cross_entropy(logits, targets)[0], -np.log(picked).mean())

    def test_gradient(self):
        rng = np.random.default_rng(0)
        logits, targets = rng.normal(size=(2, 3, 5)), rng.integers(0, 5, size=(2, 3))
        expected = numerical_grad(lambda: cross_entropy(logits, targets)[0], logits)
        np.testing.assert_allclose(cross_entropy(logits, targets)[1], expected, atol=1e-8)

    def test_confidently_wrong_stays_finite(self):
        loss, _ = cross_entropy(np.array([[1000.0, 0.0]]), np.array([1]))
        self.assertAlmostEqual(loss, 1000.0)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        config = Config(vocab_size=9, context=5, width=4, heads=2, blocks=2, hidden=8)
        self.model = Lego(config, self.rng, np.float64)
        for name, parameter in self.model.parameters().items():
            if "norm" not in name:
                parameter.value *= 25

    def test_gradients_of_every_parameter(self):
        check_layer(self, self.model, np.array([[1, 1, 2, 8], [3, 0, 1, 5]]), self.rng)

    def test_later_words_never_change_earlier_predictions(self):
        a = self.model.forward(np.array([[1, 2, 3, 4]]))
        b = self.model.forward(np.array([[1, 2, 7, 8]]))
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        self.assertFalse(np.allclose(a[:, 2:], b[:, 2:]))

    def test_untrained_model_guesses_evenly(self):
        rng = np.random.default_rng(0)
        model = Lego(Config(vocab_size=5000), rng)
        ids, targets = rng.integers(0, 5000, size=(2, 4, 32))
        logits = model.forward(ids)
        self.assertEqual(logits.dtype, np.float32)
        self.assertAlmostEqual(cross_entropy(logits, targets)[0], math.log(5000), delta=0.15)


if __name__ == "__main__":
    unittest.main()
