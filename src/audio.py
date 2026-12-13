"""Audio decoding and silence-based word segmentation."""

from io import BytesIO
from math import ceil, gcd
from typing import NamedTuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


class AudioSegment(NamedTuple):
    start_sample: int
    end_sample: int
    samples: np.ndarray


def chain_audio_segments(signals, sample_rate=16000, pause_ms=500):
    """Concatenate mono signals in order, inserting silence between each pair."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if (
        not isinstance(pause_ms, (int, np.integer))
        or isinstance(pause_ms, (bool, np.bool_))
        or pause_ms < 0
    ):
        raise ValueError("pause_ms must be a non-negative integer")

    signals = [np.asarray(signal, dtype=np.float32) for signal in signals]
    if not signals:
        raise ValueError("Provide at least one audio signal")
    if any(
        signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all()
        for signal in signals
    ):
        raise ValueError("Expected non-empty finite mono audio signals")

    pause = np.zeros(round(sample_rate * pause_ms / 1000), dtype=np.float32)
    parts = []
    for index, signal in enumerate(signals):
        if index:
            parts.append(pause)
        parts.append(signal)
    return np.concatenate(parts)


def decode_wav(audio_bytes, target_sample_rate=16000):
    """Decode WAV bytes to finite, mono float32 audio at ``target_sample_rate``."""
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate must be positive")
    if not audio_bytes:
        raise ValueError("The WAV file is empty")

    sample_rate, data = wavfile.read(BytesIO(audio_bytes))
    if sample_rate <= 0:
        raise ValueError("The WAV sample rate must be positive")

    data = np.asarray(data)
    if data.ndim not in (1, 2) or data.size == 0:
        raise ValueError(f"Expected non-empty mono or multi-channel audio, got shape {data.shape}")

    if np.issubdtype(data.dtype, np.signedinteger):
        scale = max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max)
        signal = data.astype(np.float32) / scale
    elif np.issubdtype(data.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(data.dtype).max + 1) / 2
        signal = (data.astype(np.float32) - midpoint) / midpoint
    elif np.issubdtype(data.dtype, np.floating):
        signal = data.astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample type: {data.dtype}")

    if not np.isfinite(signal).all():
        raise ValueError("The WAV file contains non-finite audio samples")
    if signal.ndim == 2:
        signal = signal.mean(axis=1, dtype=np.float32)

    if sample_rate != target_sample_rate:
        divisor = gcd(sample_rate, target_sample_rate)
        signal = resample_poly(
            signal, target_sample_rate // divisor, sample_rate // divisor
        ).astype(np.float32)

    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("The WAV file contains no usable audio")
    return signal.astype(np.float32, copy=False)


def segment_audio(
    signal,
    sample_rate=16000,
    threshold_db=-35.0,
    min_silence_ms=300,
    min_segment_ms=120,
    padding_ms=60,
    frame_ms=20,
    hop_ms=10,
):
    """Split mono audio into voiced segments using short-time RMS and silence gaps."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {signal.shape}")
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Expected a non-empty finite audio signal")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not -100 <= threshold_db < 0:
        raise ValueError("threshold_db must be between -100 and 0")
    if min_silence_ms < 0 or min_segment_ms < 0 or padding_ms < 0:
        raise ValueError("Segmentation durations cannot be negative")
    if frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("frame_ms and hop_ms must be positive")

    frame_length = max(1, round(sample_rate * frame_ms / 1000))
    hop_length = max(1, round(sample_rate * hop_ms / 1000))
    frame_count = max(1, ceil(max(0, signal.size - frame_length) / hop_length) + 1)
    padded_length = (frame_count - 1) * hop_length + frame_length
    framed = np.pad(signal, (0, padded_length - signal.size))
    frames = np.lib.stride_tricks.sliding_window_view(framed, frame_length)[::hop_length]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(rms.max())
    if peak_rms <= np.finfo(np.float32).eps:
        return []

    active = rms >= peak_rms * (10.0 ** (threshold_db / 20.0))
    edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    max_silence_frames = int(min_silence_ms * sample_rate / 1000 / hop_length)

    merged = []
    start = int(starts[0])
    end = int(ends[0])
    for next_start, next_end in zip(starts[1:], ends[1:]):
        next_start = int(next_start)
        next_end = int(next_end)
        if next_start - end <= max_silence_frames:
            end = next_end
        else:
            merged.append((start, end))
            start, end = next_start, next_end
    merged.append((start, end))

    min_segment_samples = int(min_segment_ms * sample_rate / 1000)
    padding_samples = int(padding_ms * sample_rate / 1000)
    segments = []
    for start_frame, end_frame in merged:
        active_start = start_frame * hop_length
        active_end = min((end_frame - 1) * hop_length + frame_length, signal.size)
        if active_end - active_start < min_segment_samples:
            continue
        start_sample = max(0, active_start - padding_samples)
        end_sample = min(signal.size, active_end + padding_samples)
        segments.append(
            AudioSegment(
                start_sample=start_sample,
                end_sample=end_sample,
                samples=signal[start_sample:end_sample].copy(),
            )
        )
    return segments
