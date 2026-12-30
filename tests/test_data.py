import unittest

import numpy as np

from lego.data import get_batch, split_text


class DataTest(unittest.TestCase):
    def test_split_keeps_all_text_in_order(self):
        train, val = split_text("abcdefghij", 0.9)
        self.assertEqual((train, val), ("abcdefghi", "j"))

    def test_targets_are_inputs_shifted_by_one(self):
        x, y = get_batch(np.arange(100), 16, 8, np.random.default_rng(0))
        self.assertEqual(x.shape, (16, 8))
        np.testing.assert_array_equal(y, x + 1)

    def test_smallest_valid_text(self):
        x, y = get_batch(np.arange(9), 4, 8, np.random.default_rng(0))
        np.testing.assert_array_equal(x[0], np.arange(8))
        np.testing.assert_array_equal(y[0], np.arange(1, 9))

    def test_too_short_text_is_rejected(self):
        with self.assertRaises(ValueError):
            get_batch(np.arange(8), 4, 8, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
