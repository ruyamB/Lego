import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lego import checkpoint
from lego.evaluate import frequency_baseline, score
from lego.loss import cross_entropy
from lego.model import Config, Lego
from lego.optim import Adam, clip_gradients, learning_rate
from lego.parameter import Parameter
from lego.tokenizer import WordTokenizer


class OptimizerTest(unittest.TestCase):
    def test_first_adam_step_has_size_lr(self):
        p = Parameter(np.array([1.0, -2.0]))
        p.grad[:] = [0.5, -30.0]
        Adam([p]).step(lr=0.1)
        np.testing.assert_allclose(p.value, [0.9, -1.9])

    def test_adam_finds_the_minimum(self):
        p = Parameter(np.array([5.0, -3.0]))
        optimizer = Adam([p])
        for _ in range(500):
            p.grad[:] = 2 * (p.value - [1.0, 2.0])
            optimizer.step(lr=0.05)
        np.testing.assert_allclose(p.value, [1.0, 2.0], atol=1e-2)

    def test_clipping_limits_length_and_keeps_direction(self):
        p = Parameter(np.zeros(2))
        p.grad[:] = [3.0, 4.0]
        self.assertAlmostEqual(clip_gradients([p], 1.0), 5.0)
        np.testing.assert_allclose(p.grad, [0.6, 0.8])

    def test_learning_rate_shape(self):
        rates = [learning_rate(s, 100, 1.0, 10) for s in range(100)]
        self.assertAlmostEqual(rates[0], 0.1)
        self.assertAlmostEqual(max(rates), 1.0)
        self.assertLess(rates[-1], 0.01)


class TrainingTest(unittest.TestCase):
    def test_memorises_one_batch(self):
        rng = np.random.default_rng(0)
        config = Config(vocab_size=30, context=8, width=32, heads=4, hidden=64, dropout=0.0)
        model = Lego(config, rng)
        x, y = rng.integers(0, 30, size=(2, 4, 8))
        optimizer = Adam(model.parameters().values())
        for _ in range(300):
            optimizer.zero_grad()
            loss, grad = cross_entropy(model.forward(x), y)
            model.backward(grad)
            optimizer.step(3e-3)
        self.assertLess(loss, 0.05)
        np.testing.assert_array_equal(model.forward(x).argmax(axis=-1), y)

    def test_checkpoint_round_trip(self):
        tokenizer = WordTokenizer.from_text("to be or not to be", 10)
        model = Lego(Config(len(tokenizer), context=8, width=8, heads=2, hidden=16),
                     np.random.default_rng(1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            checkpoint.save(path, model, tokenizer)
            loaded, words = checkpoint.load(path)
        ids = np.array([tokenizer.encode("to be or")])
        np.testing.assert_array_equal(model.forward(ids), loaded.forward(ids))
        self.assertEqual(words.words, tokenizer.words)


class EvaluateTest(unittest.TestCase):
    def test_perfect_predictor_scores_full_marks(self):
        ids = np.arange(100) % 9 + 1
        result = score(lambda x: 50.0 * np.eye(10)[x % 9 + 1], ids, context=8)
        self.assertEqual((result["top1"], result["top5"]), (1.0, 1.0))
        self.assertAlmostEqual(result["loss"], 0.0)

    def test_unknown_words_do_not_count(self):
        ids = np.array([0, 0, 0, 1] * 8 + [0])
        always_unknown_then_one = np.log(np.array([0.9, 0.05, 0.02, 0.01, 0.01, 0.01]))
        result = score(lambda x: np.broadcast_to(always_unknown_then_one, (*x.shape, 6)), ids, 4)
        self.assertEqual(result["top1"], 1.0)

    def test_frequency_baseline_prefers_common_words(self):
        logits = frequency_baseline(np.array([1, 1, 1, 2]), 4)(np.zeros((1, 2), dtype=int))
        self.assertEqual(logits.shape, (1, 2, 4))
        self.assertAlmostEqual(np.exp(logits[0, 0]).sum(), 1.0)
        self.assertAlmostEqual(logits[0, 0, 1], math.log(4 / 8))


if __name__ == "__main__":
    unittest.main()
