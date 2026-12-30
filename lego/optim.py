"""Adam, gradient clipping and the learning-rate schedule."""

import math

import numpy as np


class Adam:
    """Adam with weight decay applied to weight matrices only, as in GPT."""

    def __init__(self, parameters, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        self.parameters = list(parameters)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.mean = [np.zeros_like(p.value) for p in self.parameters]
        self.square = [np.zeros_like(p.value) for p in self.parameters]

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()

    def step(self, lr):
        self.step_count += 1
        # Both averages start at zero, so early values are scaled up to compensate.
        mean_fix = 1 - self.beta1 ** self.step_count
        square_fix = 1 - self.beta2 ** self.step_count
        for p, mean, square in zip(self.parameters, self.mean, self.square):
            mean += (1 - self.beta1) * (p.grad - mean)
            square += (1 - self.beta2) * (p.grad ** 2 - square)
            if p.value.ndim > 1:
                p.value -= lr * self.weight_decay * p.value
            p.value -= lr * (mean / mean_fix) / (np.sqrt(square / square_fix) + self.eps)


def clip_gradients(parameters, max_norm):
    """Shrink all gradients together if their combined length is too large."""
    parameters = list(parameters)
    norm = math.sqrt(sum(float((p.grad ** 2).sum()) for p in parameters))
    if norm > max_norm:
        for p in parameters:
            p.grad *= max_norm / norm
    return norm


def learning_rate(step, total_steps, peak, warmup):
    """Rise linearly to the peak, then fall to zero along a cosine curve."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))
