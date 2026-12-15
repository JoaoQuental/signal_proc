"""Audio preprocessing helpers for the spoken calculator."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt


def _center_active_speech(filtered, target_length, sample_rate):
    """Center the detected active speech span into a fixed-length buffer.

    Short-time frame RMS energy is used to locate the active speech span,
    which is expanded by a safety margin to avoid clipping soft consonants.
    If no active frames are detected, the full filtered clip is centered.
    """
    frame_length = int(0.025 * sample_rate)
    hop_length = int(0.010 * sample_rate)

    start_sample = 0
    end_sample = filtered.size

    if frame_length > 0 and hop_length > 0 and filtered.size >= frame_length:
        frames = sliding_window_view(filtered, frame_length)[::hop_length]
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))

        noise_floor = np.percentile(frame_rms, 10)
        peak_rms = np.percentile(frame_rms, 95)
        threshold = noise_floor + 0.1 * (peak_rms - noise_floor)

        active_frames = np.flatnonzero(frame_rms > threshold)
        if active_frames.size > 0:
            first_frame = int(active_frames[0])
            last_frame = int(active_frames[-1])
            start_sample = first_frame * hop_length
            end_sample = last_frame * hop_length + frame_length

            margin = int(0.12 * sample_rate)
            start_sample = max(0, start_sample - margin)
            end_sample = min(filtered.size, end_sample + margin)

    speech = filtered[start_sample:end_sample]
    if speech.size >= target_length:
        start = (speech.size - target_length) // 2
        return speech[start:start + target_length].astype(np.float32).copy()

    fixed = np.zeros(target_length, dtype=np.float32)
    left = (target_length - speech.size) // 2
    fixed[left:left + speech.size] = speech
    return fixed


def preprocess_clip(
    signal, target_length, sample_rate=16000, eps=1e-8, center_speech=True
):
    """Band-pass filter, center speech to a fixed length, and normalize to unit RMS."""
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

    if center_speech:
        fixed = _center_active_speech(filtered, target_length, sample_rate)
    elif filtered.size >= target_length:
        start = (filtered.size - target_length) // 2
        fixed = filtered[start:start + target_length].astype(np.float32).copy()
    else:
        left = (target_length - filtered.size) // 2
        fixed = np.zeros(target_length, dtype=np.float32)
        fixed[left:left + filtered.size] = filtered

    fixed -= np.mean(fixed, dtype=np.float32)
    rms = np.sqrt(np.mean(fixed ** 2, dtype=np.float32))
    fixed /= rms + eps
    return fixed.astype(np.float32)


def preprocess_samples(
    samples, target_length, sample_rate=16000, center_speech=True
):
    """Preprocess every clip in a keyword-to-clips mapping."""
    return {
        word: tuple(
            clip._replace(
                signal=preprocess_clip(
                    clip.signal,
                    target_length=target_length,
                    sample_rate=sample_rate,
                    center_speech=center_speech,
                )
            )
            for clip in clips
        )
        for word, clips in samples.items()
    }
