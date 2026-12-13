"""Feature extraction for spoken-word audio."""

import numpy as np
from scipy.fft import dct
from scipy.signal import get_window


def _hz_to_mel(frequency):
    return 2595.0 * np.log10(1.0 + frequency / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sample_rate, n_fft, n_mels):
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mel_points = np.linspace(
        _hz_to_mel(0.0),
        _hz_to_mel(sample_rate / 2.0),
        n_mels + 2,
    )
    hz_points = _mel_to_hz(mel_points)
    lower = hz_points[:-2, np.newaxis]
    center = hz_points[1:-1, np.newaxis]
    upper = hz_points[2:, np.newaxis]
    rising = (frequencies - lower) / (center - lower)
    falling = (upper - frequencies) / (upper - center)
    filters = np.maximum(0.0, np.minimum(rising, falling))
    if np.any(filters.sum(axis=1) == 0):
        raise ValueError("n_mels is too large for the selected FFT size")
    return filters.astype(np.float32)


def _log_mel_energies(
    signal,
    sample_rate,
    n_mels,
    frame_length,
    hop_length,
    n_fft,
    eps,
):
    left_pad = frame_length // 2
    right_pad = frame_length - left_pad
    padded = np.pad(signal, (left_pad, right_pad))
    frames = np.lib.stride_tricks.sliding_window_view(
        padded, frame_length
    )[::hop_length]
    window = get_window("hann", frame_length, fftbins=True).astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2
    mel_energies = power @ _mel_filterbank(sample_rate, n_fft, n_mels).T
    return np.log(np.maximum(mel_energies, eps))


def log_mel_spectrogram(
    signal,
    sample_rate=16000,
    n_mels=40,
    frame_length=400,
    hop_length=160,
    n_fft=512,
    eps=1e-10,
):
    """Return a standardized log-Mel spectrogram as ``(n_mels, frames)``."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {signal.shape}")
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Expected a non-empty finite audio signal")
    if sample_rate <= 0 or n_mels <= 0:
        raise ValueError("sample_rate and n_mels must be positive")
    if frame_length <= 0 or hop_length <= 0 or n_fft < frame_length:
        raise ValueError("Require positive frame/hop lengths and n_fft >= frame_length")
    if eps <= 0:
        raise ValueError("eps must be positive")

    spectrogram = _log_mel_energies(
        signal, sample_rate, n_mels, frame_length, hop_length, n_fft, eps
    ).T
    spectrogram -= spectrogram.mean()
    spectrogram /= max(float(spectrogram.std()), eps)
    return spectrogram.astype(np.float32, copy=False)


def mfcc_summary(
    signal,
    sample_rate=16000,
    n_mfcc=13,
    n_mels=40,
    frame_length=400,
    hop_length=160,
    n_fft=512,
    eps=1e-10,
    temporal_bins=0,
):
    """Return global and optional temporal MFCC summary features."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {signal.shape}")
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Expected a non-empty finite audio signal")
    if sample_rate <= 0 or n_mfcc <= 0 or n_mels < n_mfcc:
        raise ValueError("sample_rate and n_mfcc must be positive; n_mels >= n_mfcc")
    if frame_length <= 0 or hop_length <= 0 or n_fft < frame_length:
        raise ValueError("Require positive frame/hop lengths and n_fft >= frame_length")
    if (
        not isinstance(temporal_bins, (int, np.integer))
        or isinstance(temporal_bins, (bool, np.bool_))
        or temporal_bins < 0
    ):
        raise ValueError("temporal_bins must be a non-negative integer")

    log_mel_energies = _log_mel_energies(
        signal, sample_rate, n_mels, frame_length, hop_length, n_fft, eps
    )
    coefficients = dct(log_mel_energies, type=2, axis=1, norm="ortho")[:, :n_mfcc]

    summary = np.concatenate((coefficients.mean(axis=0), coefficients.std(axis=0)))
    if temporal_bins:
        if temporal_bins > len(coefficients):
            raise ValueError("temporal_bins cannot exceed the number of MFCC frames")
        temporal_summary = np.concatenate(
            [
                values
                for block in np.array_split(coefficients, temporal_bins)
                for values in (block.mean(axis=0), block.std(axis=0))
            ]
        )
        summary = np.concatenate((summary, temporal_summary))
    return summary.astype(np.float32, copy=False)
