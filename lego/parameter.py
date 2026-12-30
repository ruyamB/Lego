"""A trainable array together with its gradient."""

import numpy as np

INIT_STD = 0.02  # GPT's weight initialisation


class Parameter:
    def __init__(self, value):
        self.value = value
        self.grad = np.zeros_like(value)

    @classmethod
    def normal(cls, shape, rng, dtype=np.float32):
        return cls(rng.normal(0.0, INIT_STD, size=shape).astype(dtype))

    @classmethod
    def zeros(cls, shape, dtype=np.float32):
        return cls(np.zeros(shape, dtype=dtype))

    @classmethod
    def ones(cls, shape, dtype=np.float32):
        return cls(np.ones(shape, dtype=dtype))

    def zero_grad(self):
        self.grad[...] = 0
