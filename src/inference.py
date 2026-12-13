"""Model loading, spoken-word inference, and labeled-split evaluation."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from .audio import AudioSegment
from .dataset import load_clips
from .features import log_mel_spectrogram, mfcc_summary
from .preprocessing import preprocess_clip


SAMPLE_RATE = 16000
DEFAULT_MODEL_PATH = Path("models/tier1_mfcc_random_forest.joblib")


def discover_model_artifacts(directory):
    """Return available Tier 1 model artifacts in stable path order."""
    directory = Path(directory)
    return sorted(
        path for path in directory.glob("tier1_*.joblib") if path.is_file()
    )


def load_model_artifact(path=DEFAULT_MODEL_PATH):
    """Load and validate the model artifact exported by the training notebook."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run the model-export cell in "
            "spoken_calc_training.ipynb first."
        )

    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("The model artifact must be a mapping")
    if not {"model", "labels", "mfcc"}.issubset(artifact):
        raise ValueError("The model artifact is missing model, labels, or MFCC settings")

    model = artifact["model"]
    labels = artifact["labels"]
    mfcc_settings = artifact["mfcc"]
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ValueError("The model must support predict and predict_proba")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("The model artifact must contain unique class labels")
    if not isinstance(mfcc_settings, dict):
        raise ValueError("The model artifact MFCC settings must be a mapping")
    if set(mfcc_settings) - {
        "n_mfcc",
        "n_mels",
        "frame_length",
        "hop_length",
        "n_fft",
        "temporal_bins",
    }:
        raise ValueError("The model artifact contains unsupported MFCC settings")
    feature_type = artifact.get("feature_type", "mfcc_summary")
    if not isinstance(feature_type, str) or feature_type not in {
        "mfcc_summary",
        "log_mel",
    }:
        raise ValueError(f"Unsupported model feature type: {feature_type!r}")
    if feature_type == "log_mel":
        log_mel_settings = artifact.get("log_mel")
        if not isinstance(log_mel_settings, dict):
            raise ValueError("The model artifact is missing log-Mel settings")
        if set(log_mel_settings) - {
            "n_mels",
            "frame_length",
            "hop_length",
            "n_fft",
            "eps",
        }:
            raise ValueError("The model artifact contains unsupported log-Mel settings")
    return artifact


def _features_for_signal(signal, artifact):
    processed = preprocess_clip(
        signal, target_length=SAMPLE_RATE, sample_rate=SAMPLE_RATE
    )
    feature_type = artifact.get("feature_type", "mfcc_summary")
    if feature_type == "mfcc_summary":
        features = mfcc_summary(
            processed, sample_rate=SAMPLE_RATE, **artifact["mfcc"]
        )
    elif feature_type == "log_mel":
        features = log_mel_spectrogram(
            processed, sample_rate=SAMPLE_RATE, **artifact["log_mel"]
        )
    else:
        raise ValueError(f"Unsupported model feature type: {feature_type!r}")
    return processed, features


def predict_segments(segments, artifact):
    """Classify segmented audio and return labels, confidence, and signal diagnostics."""
    segments = list(segments)
    if not segments:
        raise ValueError("No speech segments were detected")

    processed_signals = []
    feature_rows = []
    for segment in segments:
        samples = segment.samples if isinstance(segment, AudioSegment) else segment
        processed, features = _features_for_signal(samples, artifact)
        processed_signals.append(processed)
        feature_rows.append(features)

    model = artifact["model"]
    features = np.stack(feature_rows)
    probabilities = np.asarray(model.predict_proba(features))
    classes = list(model.classes_)
    if probabilities.shape != (len(segments), len(classes)):
        raise ValueError("The model returned an invalid probability matrix")
    words = np.asarray(classes, dtype=object)[np.argmax(probabilities, axis=1)].tolist()

    results = []
    for index, (segment, word) in enumerate(zip(segments, words)):
        class_index = classes.index(word)
        result = {
            "word": str(word),
            "confidence": float(probabilities[index, class_index]),
            "samples": segment.samples if isinstance(segment, AudioSegment) else np.asarray(segment),
            "processed": processed_signals[index],
            "features": feature_rows[index],
        }
        if isinstance(segment, AudioSegment):
            result["start_sample"] = segment.start_sample
            result["end_sample"] = segment.end_sample
        results.append(result)
    return results


def evaluate_labeled_split(
    artifact,
    *,
    csv_path,
    data_dir,
    split="validation",
    clips_per_class=100,
):
    """Evaluate the model on a capped, labeled split loaded from dataset metadata."""
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    if clips_per_class <= 0:
        raise ValueError("clips_per_class must be positive")

    labels = list(artifact["labels"])
    clips = []
    true_labels = []
    for label in labels:
        class_clips = load_clips(
            label,
            split=split,
            quantity=clips_per_class,
            csv_path=csv_path,
            data_dir=data_dir,
            sample_rate=SAMPLE_RATE,
            valid_keywords=labels,
        )
        clips.extend(class_clips)
        true_labels.extend([label] * len(class_clips))
    if not clips:
        raise ValueError(f"No labeled clips were found for the {split!r} split")

    processed_features = [
        _features_for_signal(clip.signal, artifact)[1] for clip in clips
    ]
    predicted_labels = artifact["model"].predict(np.stack(processed_features)).tolist()
    return {
        "labels": labels,
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_f1": float(
            f1_score(
                true_labels,
                predicted_labels,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "per_class_recall": recall_score(
            true_labels,
            predicted_labels,
            labels=labels,
            average=None,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            true_labels, predicted_labels, labels=labels
        ),
        "sample_counts": {
            label: true_labels.count(label) for label in labels
        },
        "total_samples": len(clips),
    }
