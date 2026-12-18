"""Model loading, spoken-word inference, and labeled-split evaluation."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from scipy.signal import get_window

from .audio import AudioSegment
from .dataset import load_clips
from .features import (
    combined_time_frequency_features,
    frame_frequency_features,
    global_frequency_features,
    log_mel_spectrogram,
    mfcc_summary,
    time_domain_features,
)
from .preprocessing import preprocess_clip


SAMPLE_RATE = 16000
DEFAULT_MODEL_PATH = Path("models/default_tier1_frame_frequency_cnn.joblib")

_FEATURE_TYPES = {
    "mfcc_summary",
    "log_mel",
    "time_domain",
    "global_frequency",
    "frame_frequency",
    "combined_time_frequency",
}
_MODEL_FEATURE_TYPES = {
    "random_forest": {
        "mfcc_summary",
        "time_domain",
        "global_frequency",
        "combined_time_frequency",
    },
    "mlp": {
        "mfcc_summary",
        "time_domain",
        "global_frequency",
        "combined_time_frequency",
    },
    "cnn": {"log_mel", "frame_frequency"},
}
_FEATURE_SETTINGS = {
    "mfcc_summary": (
        "mfcc",
        {
            "n_mfcc",
            "n_mels",
            "frame_length",
            "hop_length",
            "n_fft",
            "temporal_bins",
        },
        set(),
    ),
    "log_mel": (
        "log_mel",
        {"n_mels", "frame_length", "hop_length", "n_fft", "eps"},
        {"n_mels", "frame_length", "hop_length", "n_fft"},
    ),
    "time_domain": (
        "time_domain",
        {
            "active_threshold",
            "active_threshold_mode",
            "frame_length",
            "hop_length",
            "n_segments",
        },
        {
            "active_threshold",
            "active_threshold_mode",
            "frame_length",
            "hop_length",
            "n_segments",
        },
    ),
    "global_frequency": (
        "global_frequency",
        {
            "n_fft",
            "n_bands",
            "band_spacing",
            "window",
            "eps",
            "log_min_frequency",
        },
        {
            "n_fft",
            "n_bands",
            "band_spacing",
            "window",
            "eps",
            "log_min_frequency",
        },
    ),
    "frame_frequency": (
        "frame_frequency",
        {
            "frame_length",
            "hop_length",
            "n_fft",
            "n_bands",
            "band_spacing",
            "window",
            "eps",
            "log_min_frequency",
        },
        {
            "frame_length",
            "hop_length",
            "n_fft",
            "n_bands",
            "band_spacing",
            "window",
            "eps",
            "log_min_frequency",
        },
    ),
    "combined_time_frequency": (
        "combined_time_frequency",
        {
            "active_threshold",
            "active_threshold_mode",
            "frame_length",
            "hop_length",
            "n_segments",
            "n_fft",
            "n_bands",
            "band_spacing",
            "window",
            "eps",
            "log_min_frequency",
        },
        {
            "active_threshold",
            "active_threshold_mode",
            "frame_length",
            "hop_length",
            "n_segments",
            "n_fft",
            "n_bands",
            "band_spacing",
            "window",
            "eps",
            "log_min_frequency",
        },
    ),
}


def _positive_integer(settings, name, default=None):
    value = settings.get(name, default)
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value <= 0
    ):
        raise ValueError(f"Model artifact setting {name!r} must be a positive integer")
    return int(value)


def _finite_number(settings, name, default=None, *, allow_zero=False):
    value = settings.get(name, default)
    if (
        not isinstance(value, (int, float, np.integer, np.floating))
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
        or (value < 0 if allow_zero else value <= 0)
    ):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(
            f"Model artifact setting {name!r} must be a finite {qualifier} number"
        )
    return float(value)


def _validate_window(settings):
    window = settings["window"]
    if isinstance(window, (bool, np.bool_)) or not isinstance(
        window, (str, tuple, int, float, np.integer, np.floating)
    ):
        raise ValueError("Model artifact window setting has an invalid type")
    if isinstance(window, str) and not window:
        raise ValueError("Model artifact window setting cannot be empty")
    if isinstance(window, (int, float, np.integer, np.floating)) and not np.isfinite(
        window
    ):
        raise ValueError("Model artifact window setting must be finite")
    try:
        values = get_window(window, 16, fftbins=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Model artifact contains an invalid window setting") from error
    if not np.isfinite(values).all():
        raise ValueError("Model artifact window setting must produce finite values")


def _validate_feature_settings(artifact, feature_type):
    setting_key, allowed, required = _FEATURE_SETTINGS[feature_type]
    settings = artifact.get(setting_key)
    if not isinstance(settings, dict):
        raise ValueError(
            f"The model artifact is missing {feature_type} feature settings"
        )
    if set(settings) - allowed:
        raise ValueError(
            f"The model artifact contains unsupported {feature_type} settings"
        )
    if required - set(settings):
        missing = sorted(required - set(settings))
        raise ValueError(
            f"The model artifact is missing required {feature_type} settings: "
            f"{', '.join(missing)}"
        )

    if feature_type == "mfcc_summary":
        n_mfcc = _positive_integer(settings, "n_mfcc", 13)
        n_mels = _positive_integer(settings, "n_mels", 40)
        frame_length = _positive_integer(settings, "frame_length", 400)
        hop_length = _positive_integer(settings, "hop_length", 160)
        n_fft = _positive_integer(settings, "n_fft", 512)
        temporal_bins = settings.get("temporal_bins", 0)
        if (
            not isinstance(temporal_bins, (int, np.integer))
            or isinstance(temporal_bins, (bool, np.bool_))
            or temporal_bins < 0
        ):
            raise ValueError(
                "Model artifact setting 'temporal_bins' must be a non-negative integer"
            )
        if n_mels < n_mfcc or n_fft < frame_length or hop_length <= 0:
            raise ValueError("Model artifact contains invalid MFCC dimensions")
        return

    if feature_type == "log_mel":
        n_mels = _positive_integer(settings, "n_mels", 40)
        frame_length = _positive_integer(settings, "frame_length", 400)
        _positive_integer(settings, "hop_length", 160)
        n_fft = _positive_integer(settings, "n_fft", 512)
        if "eps" in settings:
            _finite_number(settings, "eps")
        if n_fft < frame_length or n_mels < 1:
            raise ValueError("Model artifact contains invalid log-Mel dimensions")
        return

    if feature_type in ("time_domain", "combined_time_frequency"):
        _finite_number(settings, "active_threshold", allow_zero=True)
        if settings["active_threshold_mode"] not in ("amplitude", "energy"):
            raise ValueError("Invalid active_threshold_mode in model artifact")
        _positive_integer(settings, "frame_length")
        _positive_integer(settings, "hop_length")
        _positive_integer(settings, "n_segments")

    if feature_type in ("global_frequency", "combined_time_frequency"):
        n_fft = settings["n_fft"]
        if n_fft is not None:
            n_fft = _positive_integer(settings, "n_fft")
            if n_fft < SAMPLE_RATE:
                raise ValueError(
                    "Model artifact n_fft must be >= the preprocessed signal length"
                )
        _positive_integer(settings, "n_bands")
        if settings["band_spacing"] not in ("linear", "log"):
            raise ValueError("Invalid band_spacing in model artifact")
        _validate_window(settings)
        _finite_number(settings, "eps")
        log_min_frequency = _finite_number(settings, "log_min_frequency")
        if (
            settings["band_spacing"] == "log"
            and log_min_frequency >= SAMPLE_RATE / 2.0
        ):
            raise ValueError("log_min_frequency must be below Nyquist")

    if feature_type == "frame_frequency":
        frame_length = _positive_integer(settings, "frame_length")
        _positive_integer(settings, "hop_length")
        n_fft = _positive_integer(settings, "n_fft")
        if n_fft < frame_length:
            raise ValueError("Model artifact n_fft must be >= frame_length")
        _positive_integer(settings, "n_bands")
        if settings["band_spacing"] not in ("linear", "log"):
            raise ValueError("Invalid band_spacing in model artifact")
        _validate_window(settings)
        _finite_number(settings, "eps")
        log_min_frequency = _finite_number(settings, "log_min_frequency")
        if (
            settings["band_spacing"] == "log"
            and log_min_frequency >= SAMPLE_RATE / 2.0
        ):
            raise ValueError("log_min_frequency must be below Nyquist")

    if feature_type == "combined_time_frequency":
        if settings["n_fft"] is not None:
            _positive_integer(settings, "n_fft")


def discover_model_artifacts(directory):
    """Return available model artifacts, with protected default models first."""
    directory = Path(directory)
    paths = [
        path
        for pattern in ("default_tier1_*.joblib", "tier1_*.joblib")
        for path in directory.glob(pattern)
        if path.is_file()
    ]
    return sorted(paths, key=lambda path: (not path.name.startswith("default_"), path.name))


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
    if not {"model", "labels"}.issubset(artifact):
        raise ValueError("The model artifact is missing model or labels")

    model = artifact["model"]
    labels = artifact["labels"]
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ValueError("The model must support predict and predict_proba")
    try:
        labels_valid = len(labels) > 0 and len(set(labels)) == len(labels)
    except (TypeError, ValueError):
        labels_valid = False
    if not labels_valid:
        raise ValueError("The model artifact must contain unique class labels")

    feature_type = artifact.get("feature_type", "mfcc_summary")
    explicit_feature_type = "feature_type" in artifact
    if not isinstance(feature_type, str) or feature_type not in _FEATURE_TYPES:
        raise ValueError(f"Unsupported model feature type: {feature_type!r}")
    model_type = artifact.get("model_type")
    if model_type is not None:
        if not isinstance(model_type, str) or model_type not in _MODEL_FEATURE_TYPES:
            raise ValueError(f"Unsupported model type: {model_type!r}")
        if (
            explicit_feature_type
            and feature_type not in _MODEL_FEATURE_TYPES[model_type]
        ):
            raise ValueError(
                f"Feature type {feature_type!r} is incompatible with "
                f"model type {model_type!r}"
            )

    # Older notebooks included both settings mappings. Continue validating any
    # such metadata, while requiring only the mapping selected by feature_type.
    for metadata_feature in ("mfcc_summary", "log_mel"):
        settings_key = _FEATURE_SETTINGS[metadata_feature][0]
        if settings_key in artifact and metadata_feature != feature_type:
            _validate_feature_settings(
                {settings_key: artifact[settings_key]}, metadata_feature
            )
    _validate_feature_settings(artifact, feature_type)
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
    elif feature_type == "time_domain":
        features = time_domain_features(
            processed, sample_rate=SAMPLE_RATE, **artifact["time_domain"]
        )
    elif feature_type == "global_frequency":
        features = global_frequency_features(
            processed, sample_rate=SAMPLE_RATE, **artifact["global_frequency"]
        )
    elif feature_type == "frame_frequency":
        # Training and inference both orient this extractor's (frames, bands)
        # result into the CNN's expected (bands, frames) input.
        features = frame_frequency_features(
            processed, sample_rate=SAMPLE_RATE, **artifact["frame_frequency"]
        ).T
    elif feature_type == "combined_time_frequency":
        features = combined_time_frequency_features(
            processed,
            sample_rate=SAMPLE_RATE,
            **artifact["combined_time_frequency"],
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
