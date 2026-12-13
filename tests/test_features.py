import unittest

import numpy as np

from src.features import mfcc_summary


class MFCCTest(unittest.TestCase):
    def test_summary_has_26_finite_float32_values(self):
        sample_rate = 16000
        time = np.arange(sample_rate) / sample_rate
        signal = np.sin(2 * np.pi * 440 * time).astype(np.float32)

        features = mfcc_summary(signal)

        self.assertEqual(features.shape, (26,))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())

    def test_silence_produces_finite_features(self):
        features = mfcc_summary(np.zeros(16000, dtype=np.float32))

        self.assertEqual(features.shape, (26,))
        self.assertTrue(np.isfinite(features).all())

    def test_rejects_non_mono_input(self):
        with self.assertRaises(ValueError):
            mfcc_summary(np.zeros((2, 16000), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
