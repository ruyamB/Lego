import unittest

import numpy as np

from lego.functional import relu, relu_backward, softmax, softmax_backward
from tests.gradcheck import numerical_grad


class FunctionalTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_softmax_matches_the_formula(self):
        z = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(softmax(z), np.exp(z) / np.exp(z).sum())

    def test_softmax_rows_sum_to_one(self):
        np.testing.assert_allclose(softmax(self.rng.normal(size=(2, 3, 5))).sum(axis=-1), 1.0)

    def test_softmax_survives_extreme_inputs(self):
        with np.errstate(over="raise", invalid="raise"):
            np.testing.assert_allclose(softmax(np.array([1e4, 0.0, -1e4])), [1, 0, 0])

    def test_softmax_gives_zero_to_minus_infinity(self):
        np.testing.assert_allclose(softmax(np.array([0.0, -np.inf, 0.0])), [0.5, 0, 0.5])

    def test_softmax_gradient(self):
        z, weights = self.rng.normal(size=(2, 3, 5)), self.rng.normal(size=(2, 3, 5))
        expected = numerical_grad(lambda: float((softmax(z) * weights).sum()), z)
        np.testing.assert_allclose(softmax_backward(softmax(z), weights), expected, atol=1e-8)

    def test_relu(self):
        np.testing.assert_array_equal(relu(np.array([-2.0, 0.0, 3.0])), [0, 0, 3])

    def test_relu_gradient(self):
        x, weights = self.rng.normal(size=(4, 5)), self.rng.normal(size=(4, 5))
        expected = numerical_grad(lambda: float((relu(x) * weights).sum()), x)
        np.testing.assert_allclose(relu_backward(x, weights), expected, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
