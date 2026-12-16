import importlib.util
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.inference import load_model_artifact, predict_segments
from src.features import (
    combined_time_frequency_features,
    global_frequency_features,
    time_domain_features,
)
from src.models import SpectrogramCNNClassifier


class FixedLengthClassifierCompatibilityTest(unittest.TestCase):
    @staticmethod
    def _dataset(extractor):
        signals = []
        labels = []
        sample_rate = 16000
        time = np.arange(1600) / sample_rate
        for label, base_frequency in (("low", 220), ("high", 880)):
            for offset in (0, 20, 40):
                signals.append(
                    (0.5 * np.sin(2 * np.pi * (base_frequency + offset) * time))
                    .astype(np.float32)
                )
                labels.append(label)
        features = np.stack(
            [extractor(signal) for signal in signals]
        )
        return features, np.asarray(labels)

    def test_random_forest_and_scaled_mlp_fit_all_fixed_length_features(self):
        extractors = {
            "time_domain": time_domain_features,
            "global_frequency": global_frequency_features,
            "combined_time_frequency": combined_time_frequency_features,
        }
        for feature_type, extractor in extractors.items():
            with self.subTest(feature_type=feature_type):
                features, labels = self._dataset(extractor)
                estimators = (
                    RandomForestClassifier(n_estimators=5, random_state=42),
                    make_pipeline(
                        StandardScaler(),
                        MLPClassifier(
                            hidden_layer_sizes=(4,),
                            solver="lbfgs",
                            max_iter=40,
                            random_state=42,
                        ),
                    ),
                )
                for estimator in estimators:
                    with self.subTest(
                        feature_type=feature_type,
                        estimator=type(estimator).__name__,
                    ):
                        estimator.fit(features, labels)
                        predictions = estimator.predict(features[:2])
                        probabilities = estimator.predict_proba(features[:2])

                        self.assertEqual(predictions.shape, (2,))
                        self.assertTrue(set(predictions).issubset(set(labels)))
                        self.assertEqual(probabilities.shape, (2, 2))
                        self.assertTrue(np.isfinite(probabilities).all())
                        np.testing.assert_allclose(
                            probabilities.sum(axis=1), 1.0, atol=1e-6
                        )
                        if isinstance(estimator, Pipeline):
                            self.assertIsInstance(
                                estimator.named_steps["standardscaler"],
                                StandardScaler,
                            )


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class SpectrogramCNNTest(unittest.TestCase):
    def test_fit_and_predict_proba(self):
        rng = np.random.default_rng(42)
        features = rng.normal(size=(4, 40, 101)).astype(np.float32)
        labels = np.array(["one", "one", "two", "two"])
        model = SpectrogramCNNClassifier(
            epochs=1,
            batch_size=2,
            random_state=42,
        )

        model.fit(features, labels)
        probabilities = model.predict_proba(features[:2])

        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        self.assertEqual(model.predict(features[:2]).shape, (2,))

        artifact = {
            "model": model,
            "labels": model.classes_.tolist(),
            "feature_type": "log_mel",
            "mfcc": {"n_mfcc": 13},
            "log_mel": {
                "n_mels": 40,
                "frame_length": 400,
                "hop_length": 160,
                "n_fft": 512,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cnn.joblib"
            joblib.dump(artifact, path)
            loaded_artifact = load_model_artifact(path)

        signal = np.sin(
            2 * np.pi * 440 * np.arange(16000) / 16000
        ).astype(np.float32)
        result = predict_segments([signal], loaded_artifact)[0]
        self.assertIn(result["word"], {"one", "two"})
        self.assertEqual(result["features"].shape, (40, 101))

    def test_frame_frequency_and_log_mel_shapes_train_and_predict(self):
        rng = np.random.default_rng(7)
        for shape in ((8, 100), (40, 101)):
            with self.subTest(shape=shape):
                features = rng.normal(size=(4, *shape)).astype(np.float32)
                labels = np.array(["one", "one", "two", "two"])
                model = SpectrogramCNNClassifier(
                    epochs=1, batch_size=2, random_state=7
                )
                model.fit(features, labels)

                probabilities = model.predict_proba(features[:2])
                predictions = model.predict(features[:2])
                self.assertEqual(probabilities.shape, (2, 2))
                self.assertTrue(np.isfinite(probabilities).all())
                np.testing.assert_allclose(
                    probabilities.sum(axis=1), 1.0, atol=1e-6
                )
                self.assertEqual(predictions.shape, (2,))
                self.assertTrue(set(predictions).issubset(set(labels)))

    def test_rejects_invalid_cnn_dimensions_and_non_finite_values(self):
        model = SpectrogramCNNClassifier(epochs=1, batch_size=2)
        with self.assertRaisesRegex(ValueError, "shaped"):
            model.fit(np.ones((4, 8)), np.array(["a", "a", "b", "b"]))
        with self.assertRaisesRegex(ValueError, "finite"):
            model.fit(
                np.full((4, 8, 100), np.nan, dtype=np.float32),
                np.array(["a", "a", "b", "b"]),
            )

        model.fit(
            np.ones((4, 8, 100), dtype=np.float32),
            np.array(["a", "a", "b", "b"]),
        )
        with self.assertRaisesRegex(ValueError, "Expected CNN feature shape"):
            model.predict_proba(np.ones((1, 8, 99), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "finite"):
            model.predict_proba(np.full((1, 8, 100), np.inf, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
