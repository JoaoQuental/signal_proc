import unittest

import numpy as np

from src.features import (
    combined_time_frequency_features,
    frame_frequency_features,
    global_frequency_features,
    time_domain_features,
)


class ExtendedFeatureTest(unittest.TestCase):
    def test_feature_representations_have_documented_shapes_and_dtype(self):
        signal = np.sin(2 * np.pi * 440 * np.arange(1600) / 16000).astype(
            np.float32
        )

        time_features = time_domain_features(signal)
        global_features = global_frequency_features(signal, n_bands=6)
        frame_features = frame_frequency_features(
            signal, frame_length=256, hop_length=80, n_fft=256, n_bands=6
        )
        combined_features = combined_time_frequency_features(
            signal, n_bands=6
        )

        self.assertEqual(time_features.shape, (16,))
        self.assertEqual(global_features.shape, (12,))
        self.assertEqual(frame_features.shape, (20, 6))
        self.assertEqual(combined_features.shape, (28,))
        for features in (
            time_features,
            global_features,
            frame_features,
            combined_features,
        ):
            self.assertEqual(features.dtype, np.float32)
            self.assertTrue(np.isfinite(features).all())

    def test_silence_and_short_signal_are_finite(self):
        signal = np.zeros(3, dtype=np.float32)

        time_features = time_domain_features(signal, frame_length=32)
        global_features = global_frequency_features(signal, n_bands=4)
        frame_features = frame_frequency_features(
            signal, frame_length=32, hop_length=8, n_fft=32, n_bands=4
        )

        self.assertEqual(time_features[0], 0.0)
        self.assertTrue(np.isfinite(time_features).all())
        self.assertTrue(np.isfinite(global_features).all())
        self.assertEqual(frame_features.shape, (1, 4))
        self.assertTrue(np.isfinite(frame_features).all())

    def test_log_bands_and_invalid_parameters(self):
        signal = np.ones(512, dtype=np.float32)
        features = global_frequency_features(
            signal, sample_rate=16000, n_bands=5, band_spacing="log"
        )
        self.assertEqual(features.shape, (11,))
        with self.assertRaisesRegex(ValueError, "band_spacing"):
            frame_frequency_features(
                signal, band_spacing="invalid"
            )
        with self.assertRaisesRegex(ValueError, "at least the signal length"):
            global_frequency_features(signal, n_fft=256)

    def test_extractors_reject_invalid_signals_and_settings(self):
        extractors = (
            time_domain_features,
            global_frequency_features,
            frame_frequency_features,
            combined_time_frequency_features,
        )
        for extractor in extractors:
            with self.subTest(extractor=extractor.__name__, signal="empty"):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    extractor(np.array([], dtype=np.float32))
            with self.subTest(extractor=extractor.__name__, signal="non-finite"):
                with self.assertRaisesRegex(ValueError, "finite"):
                    extractor(np.array([0.0, np.nan], dtype=np.float32))
            with self.subTest(extractor=extractor.__name__, signal="stereo"):
                with self.assertRaisesRegex(ValueError, "mono"):
                    extractor(np.zeros((2, 8), dtype=np.float32))

        signal = np.ones(512, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "sample_rate"):
            time_domain_features(signal, sample_rate=0)
        with self.assertRaisesRegex(ValueError, "active_threshold"):
            time_domain_features(signal, active_threshold=-1)
        with self.assertRaisesRegex(ValueError, "active_threshold_mode"):
            combined_time_frequency_features(
                signal, active_threshold_mode="unknown"
            )
        with self.assertRaisesRegex(ValueError, "frame_length"):
            frame_frequency_features(signal, frame_length=0)
        with self.assertRaisesRegex(ValueError, "at least frame_length"):
            frame_frequency_features(signal, frame_length=64, n_fft=32)
        with self.assertRaisesRegex(ValueError, "window"):
            global_frequency_features(signal, window="not-a-window")
        with self.assertRaisesRegex(ValueError, "eps"):
            frame_frequency_features(signal, eps=0)
        with self.assertRaisesRegex(ValueError, "log_min_frequency"):
            combined_time_frequency_features(
                signal, band_spacing="log", log_min_frequency=8000
            )

    def test_parameters_change_the_requested_dimensions_and_behavior(self):
        signal = np.tile(np.array([0.0, 0.5], dtype=np.float32), 128)

        time_features = time_domain_features(
            signal, active_threshold=0.1, n_segments=2, frame_length=64,
            hop_length=32,
        )
        combined = combined_time_frequency_features(
            signal,
            n_segments=2,
            n_bands=3,
            frame_length=64,
            hop_length=32,
            window="boxcar",
        )
        frame_features = frame_frequency_features(
            signal, frame_length=64, hop_length=32, n_fft=64, n_bands=3,
            window="boxcar",
        )

        self.assertEqual(time_features.shape, (12,))
        self.assertAlmostEqual(float(time_features[0]), 255 / 16000)
        self.assertEqual(combined.shape, (8 + 4 + 3 + 6,))
        self.assertEqual(frame_features.shape, (8, 3))

    def test_final_frequency_band_includes_nyquist_boundary(self):
        # With an 8-sample rectangular-windowed alternating signal, all DFT
        # energy is at the Nyquist bin (4 Hz). The final band must include it.
        signal = np.power(-1.0, np.arange(8)).astype(np.float32)
        features = global_frequency_features(
            signal,
            sample_rate=8,
            n_fft=8,
            n_bands=2,
            window="boxcar",
            eps=1e-12,
        )

        self.assertAlmostEqual(float(features[1]), 20 * np.log10(8.0 / 3), places=5)


if __name__ == "__main__":
    unittest.main()
