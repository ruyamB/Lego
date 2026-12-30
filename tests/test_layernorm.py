import unittest

import numpy as np

from lego.layernorm import LayerNorm
from tests.gradcheck import check_layer


class LayerNormTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_each_word_gets_mean_zero_and_variance_one(self):
        out = LayerNorm(64, np.float64).forward(self.rng.normal(5, 3, size=(2, 3, 64)))
        np.testing.assert_allclose(out.mean(axis=-1), 0, atol=1e-10)
        np.testing.assert_allclose(out.var(axis=-1), 1, atol=1e-4)

    def test_constant_input_stays_finite(self):
        np.testing.assert_array_equal(LayerNorm(4).forward(np.full((1, 2, 4), 7.0)), 0)

    def test_gradients(self):
        layer = LayerNorm(6, np.float64)
        layer.scale.value[:] = self.rng.normal(1, 0.5, size=6)
        layer.shift.value[:] = self.rng.normal(size=6)
        check_layer(self, layer, self.rng.normal(size=(2, 3, 6)), self.rng)


if __name__ == "__main__":
    unittest.main()
