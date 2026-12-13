import unittest

import numpy as np

from src.features import log_mel_spectrogram, mfcc_summary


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

    def test_temporal_features_capture_frame_order(self):
        sample_rate = 16000
        time = np.arange(sample_rate // 2) / sample_rate
        low_tone = np.sin(2 * np.pi * 220 * time)
        high_tone = np.sin(2 * np.pi * 2200 * time)
        signal = np.concatenate((low_tone, high_tone)).astype(np.float32)

        forward = mfcc_summary(signal, temporal_bins=4)
        reverse = mfcc_summary(signal[::-1], temporal_bins=4)

        self.assertEqual(forward.shape, (130,))
        self.assertTrue(np.isfinite(forward).all())
        self.assertFalse(np.allclose(forward[26:], reverse[26:]))

    def test_temporal_bins_must_be_non_negative_integer(self):
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            mfcc_summary(np.zeros(16000, dtype=np.float32), temporal_bins=-1)

    def test_rejects_non_mono_input(self):
        with self.assertRaises(ValueError):
            mfcc_summary(np.zeros((2, 16000), dtype=np.float32))

    def test_log_mel_spectrogram_has_mel_by_frame_shape(self):
        features = log_mel_spectrogram(np.zeros(16000, dtype=np.float32))

        self.assertEqual(features.shape, (40, 101))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
