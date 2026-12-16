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

#
#
#
#
#
#
#
#
#
#
# added:

def _validate_new_feature_signal(signal):
    """Return mono audio as float64, validating it for the new feature APIs."""
    try:
        raw_values = np.asarray(signal)
        if np.iscomplexobj(raw_values):
            raise ValueError("Expected real-valued mono audio")
        values = np.asarray(raw_values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("Expected a non-empty finite one-dimensional audio signal") from error
    if values.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {values.shape}")
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Expected a non-empty finite audio signal")
    return values


def _validate_new_positive_integer(value, name):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_new_sample_rate(sample_rate):
    if (
        not isinstance(sample_rate, (int, float, np.integer, np.floating))
        or isinstance(sample_rate, (bool, np.bool_))
        or not np.isfinite(sample_rate)
        or sample_rate <= 0
    ):
        raise ValueError("sample_rate must be a finite positive number")
    return float(sample_rate)


def _new_window_values(window, length):
    """Create and validate a periodic window for the new DFT features."""
    try:
        values = np.asarray(get_window(window, length, fftbins=True), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid window specification: {window!r}") from error
    if values.shape != (length,) or not np.isfinite(values).all():
        raise ValueError("window must produce one finite value per sample")
    return values


def _new_centered_frames(signal, frame_length, hop_length):
    """Frame at hop-spaced centers; return at least one padded frame."""
    frame_count = max(1, int(np.ceil(signal.size / hop_length)))
    left_padding = frame_length // 2
    last_start = (frame_count - 1) * hop_length
    required_size = left_padding + last_start + frame_length
    right_padding = max(0, required_size - (left_padding + signal.size))
    padded = np.pad(signal, (left_padding, right_padding))
    return np.lib.stride_tricks.sliding_window_view(
        padded, frame_length
    )[::hop_length][:frame_count]


def _new_frequency_band_edges(sample_rate, n_bands, band_spacing, log_min_frequency):
    """Return ordered, non-overlapping band edges from zero to Nyquist."""
    if band_spacing not in ("linear", "log"):
        raise ValueError("band_spacing must be 'linear' or 'log'")
    nyquist = sample_rate / 2.0
    if band_spacing == "linear":
        return np.linspace(0.0, nyquist, n_bands + 1, dtype=np.float64)

    if (
        not isinstance(log_min_frequency, (int, float, np.integer, np.floating))
        or isinstance(log_min_frequency, (bool, np.bool_))
        or not np.isfinite(log_min_frequency)
        or log_min_frequency <= 0
        or log_min_frequency >= nyquist
    ):
        raise ValueError(
            "log_min_frequency must be finite, positive, and below the Nyquist frequency"
        )
    if n_bands == 1:
        return np.array([0.0, nyquist], dtype=np.float64)
    positive_edges = np.geomspace(
        float(log_min_frequency), nyquist, n_bands, dtype=np.float64
    )
    return np.concatenate(([0.0], positive_edges))


def _new_band_means(magnitudes, frequencies, edges):
    """Mean magnitude per disjoint band; empty discrete bands have zero mean."""
    means = np.zeros(magnitudes.shape[:-1] + (len(edges) - 1,), dtype=np.float64)
    for band_index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        if band_index == means.shape[-1] - 1:
            mask = (frequencies >= lower) & (frequencies <= upper)
        else:
            mask = (frequencies >= lower) & (frequencies < upper)
        if np.any(mask):
            means[..., band_index] = np.mean(magnitudes[..., mask], axis=-1)
    return means


def time_domain_features(
    signal,
    sample_rate=16000,
    active_threshold=0.01,
    active_threshold_mode="amplitude",
    frame_length=400,
    hop_length=160,
    n_segments=4,
):
    """Extract basic, short-time, and equal-segment features from mono audio.

    The returned ``float32`` vector is ordered as: active duration in seconds
    (first-to-last sample above the threshold, including any intervening gaps;
    zero when no sample is active), peak absolute amplitude, RMS amplitude,
    whole-signal zero-crossing rate, then mean/maximum/population-standard-
    deviation of Hann-windowed short-time energy and the normalized location
    of its maximum frame. The final values are pairs of mean-square energy and
    zero-crossing rate for each of ``n_segments`` chronological equal-length
    segments. Empty segments (possible for very short inputs) contribute
    ``(0, 0)``.

    ``active_threshold_mode`` is ``"amplitude"`` (compare ``abs(signal)``) or
    ``"energy"`` (compare squared samples). Threshold comparisons are strict.
    Frames are centered at hop-spaced positions, with zero padding as needed.
    Segment energy is mean-square amplitude; all ZCRs are sign transitions per
    adjacent sample pair. The vector shape is ``(8 + 2 * n_segments,)``.
    """
    values = _validate_new_feature_signal(signal)
    sample_rate = _validate_new_sample_rate(sample_rate)
    frame_length = _validate_new_positive_integer(frame_length, "frame_length")
    hop_length = _validate_new_positive_integer(hop_length, "hop_length")
    n_segments = _validate_new_positive_integer(n_segments, "n_segments")
    if (
        not isinstance(active_threshold, (int, float, np.integer, np.floating))
        or isinstance(active_threshold, (bool, np.bool_))
        or not np.isfinite(active_threshold)
        or active_threshold < 0
    ):
        raise ValueError("active_threshold must be a finite non-negative number")
    if active_threshold_mode not in ("amplitude", "energy"):
        raise ValueError("active_threshold_mode must be 'amplitude' or 'energy'")

    comparison_values = np.abs(values)
    if active_threshold_mode == "energy":
        comparison_values = comparison_values**2
    active_indices = np.flatnonzero(comparison_values > active_threshold)
    active_duration = (
        (active_indices[-1] - active_indices[0] + 1) / sample_rate
        if active_indices.size
        else 0.0
    )
    peak_amplitude = float(np.max(np.abs(values)))
    rms_amplitude = float(np.sqrt(np.mean(values**2)))
    whole_zcr = (
        float(np.mean(np.signbit(values[1:]) != np.signbit(values[:-1])))
        if values.size > 1
        else 0.0
    )

    frames = _new_centered_frames(values, frame_length, hop_length)
    window = _new_window_values("hann", frame_length)
    frame_energy = np.sum((frames * window) ** 2, axis=1)
    max_frame_index = int(np.argmax(frame_energy))
    max_frame_position = (
        max_frame_index / (len(frame_energy) - 1) if len(frame_energy) > 1 else 0.0
    )

    segment_features = []
    for segment in np.array_split(values, n_segments):
        if segment.size == 0:
            segment_features.extend((0.0, 0.0))
            continue
        segment_energy = float(np.mean(segment**2))
        segment_zcr = (
            float(np.mean(np.signbit(segment[1:]) != np.signbit(segment[:-1])))
            if segment.size > 1
            else 0.0
        )
        segment_features.extend((segment_energy, segment_zcr))

    return np.asarray(
        [
            active_duration,
            peak_amplitude,
            rms_amplitude,
            whole_zcr,
            float(np.mean(frame_energy)),
            float(np.max(frame_energy)),
            float(np.std(frame_energy)),
            max_frame_position,
            *segment_features,
        ],
        dtype=np.float32,
    )


def global_frequency_features(
    signal,
    sample_rate=16000,
    n_fft=None,
    n_bands=8,
    band_spacing="linear",
    window="hann",
    eps=1e-10,
    log_min_frequency=1.0,
):
    """Extract global DFT band magnitudes and spectral descriptors.

    The complete signal is windowed before ``rfft``; ``n_fft`` defaults to the
    signal length and, when provided, may pad but never truncate the signal.
    The returned ``float32`` vector is ordered as: mean magnitude in each band
    converted to dB (bands run low-to-high from 0 Hz to Nyquist), spectral
    centroid in Hz, magnitude-weighted spectral spread in Hz, the first DFT
    frequency bin at or above 85% cumulative squared-magnitude energy in Hz,
    then energy ratios for 0–1 kHz, 1–4 kHz, and 4–8 kHz. Ratios use the total
    energy over the complete spectrum, so energy above 8 kHz remains in the
    denominator. Out-of-Nyquist portions contribute no energy. The shape is
    ``(n_bands + 6,)``; silence produces finite zero descriptors and dB-floored
    band values.

    ``band_spacing`` is ``"linear"`` for equal-width bands or ``"log"`` for
    logarithmic bands. Log bands begin with a zero-to-``log_min_frequency``
    band, followed by geometrically spaced positive-frequency edges.
    """
    values = _validate_new_feature_signal(signal)
    sample_rate = _validate_new_sample_rate(sample_rate)
    n_bands = _validate_new_positive_integer(n_bands, "n_bands")
    if n_fft is None:
        n_fft = values.size
    else:
        n_fft = _validate_new_positive_integer(n_fft, "n_fft")
        if n_fft < values.size:
            raise ValueError("n_fft must be at least the signal length to avoid truncation")
    if (
        not isinstance(eps, (int, float, np.integer, np.floating))
        or isinstance(eps, (bool, np.bool_))
        or not np.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("eps must be a finite positive number")

    window_values = _new_window_values(window, values.size)
    spectrum = np.fft.rfft(values * window_values, n=n_fft)
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    magnitudes = np.abs(spectrum)
    edges = _new_frequency_band_edges(
        sample_rate, n_bands, band_spacing, log_min_frequency
    )
    band_means = _new_band_means(magnitudes, frequencies, edges)
    band_db = 20.0 * np.log10(np.maximum(band_means, eps))

    magnitude_total = float(np.sum(magnitudes))
    if magnitude_total > 0:
        centroid = float(np.sum(frequencies * magnitudes) / magnitude_total)
        spread = float(
            np.sqrt(np.sum(((frequencies - centroid) ** 2) * magnitudes) / magnitude_total)
        )
    else:
        centroid = spread = 0.0

    spectral_energy = magnitudes**2
    total_energy = float(np.sum(spectral_energy))
    if total_energy > 0:
        energy_frequency = float(
            frequencies[
                min(
                    int(np.searchsorted(np.cumsum(spectral_energy), 0.85 * total_energy)),
                    len(frequencies) - 1,
                )
            ]
        )
        ratio_masks = (
            (frequencies >= 0.0) & (frequencies < 1000.0),
            (frequencies >= 1000.0) & (frequencies < 4000.0),
            (frequencies >= 4000.0) & (frequencies <= 8000.0),
        )
        energy_ratios = [
            float(np.sum(spectral_energy[mask]) / total_energy)
            for mask in ratio_masks
        ]
    else:
        energy_frequency = 0.0
        energy_ratios = [0.0, 0.0, 0.0]

    return np.asarray(
        [*band_db, centroid, spread, energy_frequency, *energy_ratios],
        dtype=np.float32,
    )


def frame_frequency_features(
    signal,
    sample_rate=16000,
    frame_length=400,
    hop_length=160,
    n_fft=512,
    n_bands=8,
    band_spacing="linear",
    window="hann",
    eps=1e-10,
    log_min_frequency=1.0,
):
    """Return a time-evolving, windowed DFT band-magnitude representation.

    Frames are centered at hop-spaced positions and zero-padded at the signal
    boundaries; a signal shorter than ``frame_length`` yields one frame.
    ``n_fft`` must be at least ``frame_length``. Each row corresponds to one
    chronological frame, and columns are low-to-high frequency bands spanning
    0 Hz to Nyquist (equal-width for ``band_spacing="linear"``, logarithmically
    spaced for ``"log"``). Values are mean magnitudes in each band converted
    to dB with ``eps`` as the magnitude floor. The ``float32`` output shape is
    ``(ceil(signal_length / hop_length), n_bands)`` (at least one frame).
    """
    values = _validate_new_feature_signal(signal)
    sample_rate = _validate_new_sample_rate(sample_rate)
    frame_length = _validate_new_positive_integer(frame_length, "frame_length")
    hop_length = _validate_new_positive_integer(hop_length, "hop_length")
    n_fft = _validate_new_positive_integer(n_fft, "n_fft")
    n_bands = _validate_new_positive_integer(n_bands, "n_bands")
    if n_fft < frame_length:
        raise ValueError("n_fft must be at least frame_length")
    if (
        not isinstance(eps, (int, float, np.integer, np.floating))
        or isinstance(eps, (bool, np.bool_))
        or not np.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("eps must be a finite positive number")

    frames = _new_centered_frames(values, frame_length, hop_length)
    window_values = _new_window_values(window, frame_length)
    spectra = np.fft.rfft(frames * window_values, n=n_fft, axis=1)
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    edges = _new_frequency_band_edges(
        sample_rate, n_bands, band_spacing, log_min_frequency
    )
    band_means = _new_band_means(np.abs(spectra), frequencies, edges)
    return (20.0 * np.log10(np.maximum(band_means, eps))).astype(np.float32)


def combined_time_frequency_features(
    signal,
    sample_rate=16000,
    active_threshold=0.01,
    active_threshold_mode="amplitude",
    frame_length=400,
    hop_length=160,
    n_segments=4,
    n_fft=None,
    n_bands=8,
    band_spacing="linear",
    window="hann",
    eps=1e-10,
    log_min_frequency=1.0,
):
    """Concatenate all time-domain and global-frequency features.

    The result is ordered as the complete ``time_domain_features`` vector
    followed by the complete ``global_frequency_features`` vector. Frame-based
    frequency features are intentionally excluded. The ``float32`` output has
    shape ``(8 + 2 * n_segments + n_bands + 6,)``.
    """
    time_features = time_domain_features(
        signal,
        sample_rate=sample_rate,
        active_threshold=active_threshold,
        active_threshold_mode=active_threshold_mode,
        frame_length=frame_length,
        hop_length=hop_length,
        n_segments=n_segments,
    )
    frequency_features = global_frequency_features(
        signal,
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_bands=n_bands,
        band_spacing=band_spacing,
        window=window,
        eps=eps,
        log_min_frequency=log_min_frequency,
    )
    return np.concatenate((time_features, frequency_features)).astype(
        np.float32, copy=False
    )
