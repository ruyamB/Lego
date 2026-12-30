import unittest

import numpy as np

from lego.block import TransformerBlock
from tests.gradcheck import check_layer


class RepeatedDropout:
    """Runs a block in training mode with the same dropout masks every time."""

    def __init__(self, block):
        self.block = block
        self.parameters = block.parameters
        self.backward = block.backward

    def forward(self, x):
        rng = np.random.default_rng(42)
        for layer in (self.block.attention.dropout, self.block.dropout1, self.block.dropout2):
            layer.rng = rng
        return self.block.forward(x, training=True)


class BlockTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.x = self.rng.normal(size=(2, 3, 4))

    def make(self, dropout=0.0):
        block = TransformerBlock(4, 2, 8, 5, self.rng, dropout, np.float64)
        for name, parameter in block.parameters().items():
            if "norm" not in name:
                parameter.value *= 25
        return block

    def test_gradients(self):
        check_layer(self, self.make(), self.x, self.rng)

    def test_gradients_with_dropout_on(self):
        check_layer(self, RepeatedDropout(self.make(dropout=0.3)), self.x, self.rng)

    def test_residual_carries_input_when_layers_output_zero(self):
        block = self.make()
        for name, parameter in block.parameters().items():
            if "norm" not in name:
                parameter.value[...] = 0
        expected = block.norm2.forward(block.norm1.forward(self.x))
        np.testing.assert_allclose(block.forward(self.x), expected)

    def test_stays_causal(self):
        block = self.make()
        before = block.forward(self.x)
        changed = self.x.copy()
        changed[:, -1] += 10
        np.testing.assert_array_equal(before[:, :-1], block.forward(changed)[:, :-1])


if __name__ == "__main__":
    unittest.main()
