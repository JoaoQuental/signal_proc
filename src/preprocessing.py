"""Audio preprocessing helpers for the spoken calculator."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def preprocess_clip(signal, target_length, sample_rate=16000, eps=1e-8):
    """Band-pass filter, center to a fixed length, and normalize to unit RMS."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {signal.shape}")
    if signal.size == 0:
        raise ValueError("Expected a non-empty audio signal")
    if target_length <= 0:
        raise ValueError("target_length must be positive")
    if sample_rate <= 2 * 7500:
        raise ValueError("sample_rate must be greater than 15000 Hz")

    sos = butter(
        4, (80, 7500), btype="bandpass", fs=sample_rate, output="sos"
    )
    filtered = sosfiltfilt(sos, signal)
    filtered -= np.mean(filtered, dtype=np.float32)

    if filtered.size >= target_length:
        start = (filtered.size - target_length) // 2
        fixed = filtered[start:start + target_length].copy()
    else:
        left = (target_length - filtered.size) // 2
        fixed = np.pad(filtered, (left, target_length - filtered.size - left))

    fixed -= np.mean(fixed, dtype=np.float32)
    rms = np.sqrt(np.mean(fixed ** 2, dtype=np.float32))
    fixed /= rms + eps
    return fixed.astype(np.float32)


def preprocess_samples(samples, target_length, sample_rate=16000):
    """Preprocess every clip in a keyword-to-clips mapping."""
    return {
        word: tuple(
            clip._replace(
                signal=preprocess_clip(
                    clip.signal, target_length=target_length, sample_rate=sample_rate
                )
            )
            for clip in clips
        )
        for word, clips in samples.items()
    }
