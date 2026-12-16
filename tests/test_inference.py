import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
from scipy.io import wavfile

from src.audio import AudioSegment
from src.inference import (
    discover_model_artifacts,
    evaluate_labeled_split,
    _features_for_signal,
    load_model_artifact,
    predict_segments,
)


class _ConstantClassifier:
    classes_ = np.array(["one", "two"])

    def predict(self, features):
        return np.full(len(features), "one")

    def predict_proba(self, features):
        return np.tile([0.8, 0.2], (len(features), 1))


_ARTIFACT_SETTINGS = {
    "mfcc_summary": {
        "mfcc": {
            "n_mfcc": 13,
            "n_mels": 40,
            "frame_length": 400,
            "hop_length": 160,
            "n_fft": 512,
            "temporal_bins": 4,
        },
    },
    "log_mel": {
        "log_mel": {
            "n_mels": 40,
            "frame_length": 400,
            "hop_length": 160,
            "n_fft": 512,
            "eps": 1e-10,
        },
    },
    "time_domain": {
        "time_domain": {
            "active_threshold": 0.02,
            "active_threshold_mode": "energy",
            "frame_length": 320,
            "hop_length": 160,
            "n_segments": 3,
        },
    },
    "global_frequency": {
        "global_frequency": {
            "n_fft": None,
            "n_bands": 4,
            "band_spacing": "log",
            "window": "boxcar",
            "eps": 1e-9,
            "log_min_frequency": 10.0,
        },
    },
    "frame_frequency": {
        "frame_frequency": {
            "frame_length": 256,
            "hop_length": 160,
            "n_fft": 256,
            "n_bands": 4,
            "band_spacing": "linear",
            "window": "hann",
            "eps": 1e-10,
            "log_min_frequency": 1.0,
        },
    },
    "combined_time_frequency": {
        "combined_time_frequency": {
            "active_threshold": 0.01,
            "active_threshold_mode": "amplitude",
            "frame_length": 400,
            "hop_length": 160,
            "n_segments": 2,
            "n_fft": None,
            "n_bands": 3,
            "band_spacing": "linear",
            "window": "hann",
            "eps": 1e-10,
            "log_min_frequency": 1.0,
        },
    },
}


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

    def test_saves_and_loads_every_feature_artifact_with_settings(self):
        model_types = {
            "mfcc_summary": "mlp",
            "log_mel": "cnn",
            "time_domain": "random_forest",
            "global_frequency": "mlp",
            "frame_frequency": "cnn",
            "combined_time_frequency": "random_forest",
        }
        with tempfile.TemporaryDirectory() as directory:
            for feature_type, settings in _ARTIFACT_SETTINGS.items():
                with self.subTest(feature_type=feature_type):
                    artifact = {
                        "model": _ConstantClassifier(),
                        "model_type": model_types[feature_type],
                        "labels": ["one", "two"],
                        "feature_type": feature_type,
                        **settings,
                    }
                    path = Path(directory) / f"{feature_type}.joblib"
                    joblib.dump(artifact, path)
                    loaded = load_model_artifact(path)

                    self.assertIsInstance(loaded["model"], _ConstantClassifier)
                    self.assertEqual(loaded["model_type"], model_types[feature_type])
                    self.assertEqual(loaded["labels"], ["one", "two"])
                    self.assertEqual(loaded["feature_type"], feature_type)
                    settings_key = next(iter(settings))
                    self.assertEqual(
                        loaded[settings_key],
                        settings[settings_key],
                    )

    def test_rejects_incomplete_and_incompatible_feature_artifacts(self):
        invalid_artifacts = (
            (
                {
                    "model": _ConstantClassifier(),
                    "labels": ["one", "two"],
                    "feature_type": "frame_frequency",
                    "model_type": "cnn",
                },
                "missing frame_frequency feature settings",
            ),
            (
                {
                    "model": _ConstantClassifier(),
                    "labels": ["one", "two"],
                    "feature_type": "not-a-feature",
                    "mfcc": {},
                },
                "Unsupported model feature type",
            ),
            (
                {
                    "model": _ConstantClassifier(),
                    "labels": ["one", "two"],
                    "feature_type": "frame_frequency",
                    "model_type": "mlp",
                    **_ARTIFACT_SETTINGS["frame_frequency"],
                },
                "incompatible",
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, (artifact, message) in enumerate(invalid_artifacts):
                with self.subTest(index=index):
                    path = Path(directory) / f"invalid-{index}.joblib"
                    joblib.dump(artifact, path)
                    with self.assertRaisesRegex(ValueError, message):
                        load_model_artifact(path)

    def test_dispatches_all_feature_types_with_stored_settings(self):
        import src.inference as inference

        extractor_by_feature = {
            "mfcc_summary": "mfcc_summary",
            "log_mel": "log_mel_spectrogram",
            "time_domain": "time_domain_features",
            "global_frequency": "global_frequency_features",
            "frame_frequency": "frame_frequency_features",
            "combined_time_frequency": "combined_time_frequency_features",
        }
        processed = np.full(16000, 0.25, dtype=np.float32)
        raw_signal = np.ones(800, dtype=np.float32)

        for feature_type, settings_mapping in _ARTIFACT_SETTINGS.items():
            with self.subTest(feature_type=feature_type):
                extractor_name = extractor_by_feature[feature_type]
                settings_key, settings = next(iter(settings_mapping.items()))
                output_shape = {
                    "mfcc_summary": (130,),
                    "log_mel": (40, 101),
                    "time_domain": (14,),
                    "global_frequency": (10,),
                    "frame_frequency": (4, 100),
                    "combined_time_frequency": (21,),
                }[feature_type]
                extractor_output_shape = (
                    output_shape[::-1]
                    if feature_type == "frame_frequency"
                    else output_shape
                )
                expected_output = np.zeros(
                    extractor_output_shape, dtype=np.float32
                )
                with mock.patch.object(
                    inference, "preprocess_clip", return_value=processed
                ) as preprocess, mock.patch.object(
                    inference,
                    extractor_name,
                    return_value=expected_output,
                ) as extractor:
                    artifact = {
                        "feature_type": feature_type,
                        settings_key: settings,
                    }
                    result_processed, features = _features_for_signal(
                        raw_signal, artifact
                    )

                preprocess.assert_called_once_with(
                    raw_signal, target_length=16000, sample_rate=16000
                )
                extractor.assert_called_once_with(
                    processed, sample_rate=16000, **settings
                )
                self.assertIs(result_processed, processed)
                self.assertEqual(features.shape, output_shape)

    def test_feature_dispatch_rejects_unsupported_feature_type(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model feature type"):
            _features_for_signal(
                np.ones(800, dtype=np.float32),
                {"feature_type": "unknown"},
            )

    def test_actual_dispatch_returns_expected_shapes_for_each_feature(self):
        signal = np.sin(
            2 * np.pi * 440 * np.arange(16000) / 16000
        ).astype(np.float32)
        expected_shapes = {
            "mfcc_summary": (130,),
            "log_mel": (40, 101),
            "time_domain": (14,),
            "global_frequency": (10,),
            "frame_frequency": (4, 100),
            "combined_time_frequency": (21,),
        }
        settings_keys = {
            "mfcc_summary": "mfcc",
            "log_mel": "log_mel",
            "time_domain": "time_domain",
            "global_frequency": "global_frequency",
            "frame_frequency": "frame_frequency",
            "combined_time_frequency": "combined_time_frequency",
        }
        for feature_type, expected_shape in expected_shapes.items():
            with self.subTest(feature_type=feature_type):
                artifact = {
                    "feature_type": feature_type,
                    settings_keys[feature_type]: _ARTIFACT_SETTINGS[
                        feature_type
                    ][settings_keys[feature_type]],
                }
                processed, features = _features_for_signal(signal, artifact)
                self.assertEqual(processed.shape, (16000,))
                self.assertEqual(features.shape, expected_shape)
                self.assertTrue(np.isfinite(features).all())

    def test_new_feature_inference_and_evaluation_use_preprocessed_signal(self):
        artifact = {
            "model": _ConstantClassifier(),
            "model_type": "random_forest",
            "labels": ["one", "two"],
            "feature_type": "time_domain",
            **_ARTIFACT_SETTINGS["time_domain"],
        }
        signal = np.sin(
            2 * np.pi * 440 * np.arange(16000) / 16000
        ).astype(np.float32)
        result = predict_segments([signal], artifact)[0]
        self.assertEqual(result["processed"].shape, (16000,))
        self.assertEqual(result["features"].shape, (14,))
        self.assertEqual(result["word"], "one")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio_path = root / "data" / "one.wav"
            audio_path.parent.mkdir()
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
                clips_per_class=1,
            )

        self.assertEqual(metrics["total_samples"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_preprocessing_runs_once_and_feature_gets_fixed_rate_signal(self):
        import src.inference as inference

        signal = np.sin(
            2 * np.pi * 330 * np.arange(12000) / 16000
        ).astype(np.float32)
        settings = _ARTIFACT_SETTINGS["global_frequency"]["global_frequency"]
        artifact = {
            "model": _ConstantClassifier(),
            "labels": ["one", "two"],
            "feature_type": "global_frequency",
            "global_frequency": settings,
        }
        original_preprocess = inference.preprocess_clip
        observed = {}

        def capture_extractor(processed, sample_rate, **kwargs):
            observed["signal"] = processed
            observed["sample_rate"] = sample_rate
            observed["settings"] = kwargs
            return np.zeros(10, dtype=np.float32)

        with mock.patch.object(
            inference, "preprocess_clip", wraps=original_preprocess
        ) as preprocess, mock.patch.object(
            inference,
            "global_frequency_features",
            side_effect=capture_extractor,
        ):
            processed, features = _features_for_signal(signal, artifact)

        preprocess.assert_called_once_with(
            signal, target_length=16000, sample_rate=16000
        )
        self.assertEqual(processed.shape, (16000,))
        self.assertIs(observed["signal"], processed)
        self.assertEqual(observed["sample_rate"], 16000)
        self.assertEqual(observed["settings"], settings)
        self.assertEqual(features.shape, (10,))


if __name__ == "__main__":
    unittest.main()
