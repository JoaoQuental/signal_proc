import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from scipy.io import wavfile

from src.audio import AudioSegment
from src.inference import (
    discover_model_artifacts,
    evaluate_labeled_split,
    load_model_artifact,
    predict_segments,
)


class _ConstantClassifier:
    classes_ = np.array(["one", "two"])

    def predict(self, features):
        return np.full(len(features), "one")

    def predict_proba(self, features):
        return np.tile([0.8, 0.2], (len(features), 1))


class ModelInferenceTest(unittest.TestCase):
    def test_discovers_model_artifacts_in_stable_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tier1_cnn.joblib").touch()
            (root / "tier1_mlp.joblib").touch()
            (root / "other_model.joblib").touch()

            paths = discover_model_artifacts(root)

        self.assertEqual(
            [path.name for path in paths],
            ["tier1_cnn.joblib", "tier1_mlp.joblib"],
        )

    def test_missing_model_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.joblib"
            with self.assertRaisesRegex(FileNotFoundError, "model-export cell"):
                load_model_artifact(missing_path)

    def test_loads_notebook_model_artifact(self):
        artifact = {
            "model": _ConstantClassifier(),
            "labels": ["one", "two"],
            "mfcc": {"n_mfcc": 13},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(artifact, path)

            loaded = load_model_artifact(path)

        self.assertEqual(loaded["labels"], ["one", "two"])

    def test_model_artifact_predicts_segment_with_confidence(self):
        artifact = {
            "model": _ConstantClassifier(),
            "labels": ["one", "two"],
            "mfcc": {
                "n_mfcc": 13,
                "n_mels": 40,
                "frame_length": 400,
                "hop_length": 160,
                "n_fft": 512,
                "temporal_bins": 4,
            },
        }
        signal = np.sin(
            2 * np.pi * 440 * np.arange(16000) / 16000
        ).astype(np.float32)
        segment = AudioSegment(100, 16100, signal)

        result = predict_segments([segment], artifact)[0]

        self.assertEqual(result["word"], "one")
        self.assertAlmostEqual(result["confidence"], 0.8)
        self.assertEqual(result["processed"].shape, (16000,))
        self.assertEqual(result["features"].shape, (130,))
        self.assertEqual(result["start_sample"], 100)

    def test_predicts_log_mel_model_segment(self):
        artifact = {
            "model": _ConstantClassifier(),
            "labels": ["one", "two"],
            "feature_type": "log_mel",
            "mfcc": {"n_mfcc": 13},
            "log_mel": {
                "n_mels": 40,
                "frame_length": 400,
                "hop_length": 160,
                "n_fft": 512,
            },
        }
        signal = np.sin(
            2 * np.pi * 440 * np.arange(16000) / 16000
        ).astype(np.float32)

        result = predict_segments([signal], artifact)[0]

        self.assertEqual(result["word"], "one")
        self.assertEqual(result["features"].shape, (40, 101))

    def test_legacy_model_artifact_uses_global_mfcc_features(self):
        artifact = {
            "model": _ConstantClassifier(),
            "labels": ["one", "two"],
            "mfcc": {"n_mfcc": 13},
        }
        signal = np.sin(
            2 * np.pi * 440 * np.arange(16000) / 16000
        ).astype(np.float32)

        result = predict_segments([signal], artifact)[0]

        self.assertEqual(result["features"].shape, (26,))

    def test_evaluates_labeled_validation_split(self):
        artifact = {
            "model": _ConstantClassifier(),
            "labels": ["one", "two"],
            "mfcc": {
                "n_mfcc": 13,
                "n_mels": 40,
                "frame_length": 400,
                "hop_length": 160,
                "n_fft": 512,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio_path = root / "data" / "one.wav"
            audio_path.parent.mkdir()
            signal = np.sin(
                2 * np.pi * 440 * np.arange(16000) / 16000
            )
            wavfile.write(audio_path, 16000, (signal * 16000).astype(np.int16))
            metadata = root / "dataset_info.csv"
            metadata.write_text(
                "keyword,split,is_valid,rel_path,speaker_id,gender,duration_s\n"
                "one,validation,True,data/one.wav,speaker-1,unknown,1.0\n",
                encoding="utf-8",
            )

            metrics = evaluate_labeled_split(
                artifact,
                csv_path=metadata,
                data_dir=root,
                split="validation",
                clips_per_class=5,
            )

        self.assertEqual(metrics["total_samples"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["sample_counts"]["one"], 1)
        self.assertEqual(metrics["sample_counts"]["two"], 0)


if __name__ == "__main__":
    unittest.main()
