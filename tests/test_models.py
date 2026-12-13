import importlib.util
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from src.inference import load_model_artifact, predict_segments
from src.models import SpectrogramCNNClassifier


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


if __name__ == "__main__":
    unittest.main()
