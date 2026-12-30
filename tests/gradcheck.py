"""Compare hand-written gradients with central finite differences."""

import numpy as np


def numerical_grad(loss, array, step=1e-5):
    grad = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + step
        up = loss()
        array[index] = original - step
        down = loss()
        array[index] = original
        grad[index] = (up - down) / (2 * step)
    return grad


def check_layer(test, layer, x, rng, tolerance=1e-6):
    """Check every parameter gradient, and the input gradient when x is real-valued.

    The loss is a random weighted sum of the outputs, so every output matters
    and errors cannot cancel out.
    """
    weights = rng.normal(size=layer.forward(x).shape)

    def loss():
        return float((layer.forward(x) * weights).sum())

    parameters = layer.parameters()
    for parameter in parameters.values():
        parameter.zero_grad()
    layer.forward(x)
    input_grad = layer.backward(weights)

    for name, parameter in parameters.items():
        np.testing.assert_allclose(parameter.grad, numerical_grad(loss, parameter.value),
                                   rtol=tolerance, atol=tolerance, err_msg=name)
    if np.issubdtype(x.dtype, np.floating):
        test.assertIsNotNone(input_grad)
        np.testing.assert_allclose(input_grad, numerical_grad(loss, x),
                                   rtol=tolerance, atol=tolerance, err_msg="input")
