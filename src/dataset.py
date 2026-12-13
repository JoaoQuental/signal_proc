"""Helpers for loading spoken-word clips from the prepared dataset."""

import os
import random
from collections import namedtuple
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.io import wavfile

Clip = namedtuple(
    "Clip",
    ["signal", "keyword", "rel_path", "speaker_id", "gender", "duration_s", "split"],
)


@lru_cache(maxsize=None)
def _read_metadata(csv_path):
    """Read the metadata CSV once per path and cache the resulting DataFrame."""
    return pd.read_csv(csv_path)


def load_clips(
    keyword,
    split="train",
    quantity=100,
    seed="non_random",
    *,
    csv_path,
    data_dir,
    sample_rate,
    valid_keywords,
):
    """Load up to ``quantity`` clips of one word from one dataset split.

    Parameters
    ----------
    keyword : str
        A word in ``valid_keywords``.
    split : {"train", "validation", "test"}, default "train"
        Dataset split recorded in each returned Clip.
    quantity : int, default 100
        Maximum number of clips to return. If fewer are available, all are
        returned and a warning is printed.
    seed : {"non_random", "random"} or int, default "non_random"
        ``"non_random"`` selects deterministically, ordering rows by
        ``rel_path`` before round-robin selection. ``"random"`` shuffles with
        fresh system entropy; an integer gives a repeatable random selection.
    csv_path, data_dir, sample_rate, valid_keywords
        Dataset and keyword configuration supplied by the notebook.

    Returns
    -------
    list of Clip
        Each Clip contains the normalized raw audio signal and its keyword,
        relative path, speaker, gender, duration, and split.

    Selection
    ---------
    Only rows matching the keyword, split, and ``is_valid`` flag are used.
    Clips are selected round-robin across speakers. Missing speaker IDs are
    grouped together as ``"unknown"``.
    """
    if keyword not in valid_keywords:
        raise ValueError(
            f"Unknown keyword {keyword!r}; expected one of {valid_keywords}."
        )

    if split not in ("train", "validation", "test"):
        raise ValueError(
            f"Unknown split {split!r}; expected 'train', 'validation' or 'test'."
        )

    is_int_seed = isinstance(seed, (int, np.integer)) and not isinstance(seed, bool)
    if not (seed in ("non_random", "random") or is_int_seed):
        raise ValueError(
            f"Unknown seed {seed!r}; expected 'non_random', 'random' or an int."
        )

    metadata = _read_metadata(csv_path)
    mask = (
        (metadata["keyword"] == keyword)
        & (metadata["split"] == split)
        & metadata["is_valid"]
    )
    candidates = metadata.loc[
        mask, ["rel_path", "speaker_id", "gender", "duration_s"]
    ].sort_values("rel_path", kind="stable")

    available = len(candidates)
    if quantity > available:
        print(
            f"Warning: requested {quantity} clips for {keyword!r} ({split}), "
            f"but only {available} are available."
        )

    groups = {}
    for row in candidates.itertuples(index=False):
        speaker = "unknown" if pd.isna(row.speaker_id) else row.speaker_id
        groups.setdefault(speaker, []).append(row)

    speaker_order = list(groups)
    if seed != "non_random":
        rng = random.Random() if seed == "random" else random.Random(int(seed))
        rng.shuffle(speaker_order)
        for speaker in speaker_order:
            rng.shuffle(groups[speaker])

    selected = []
    round_index = 0
    while len(selected) < quantity:
        added_in_round = False
        for speaker in speaker_order:
            speaker_clips = groups[speaker]
            if round_index < len(speaker_clips):
                selected.append(speaker_clips[round_index])
                added_in_round = True
                if len(selected) == quantity:
                    break
        if not added_in_round:
            break
        round_index += 1

    clips = []
    for row in selected:
        path = os.path.join(data_dir, row.rel_path)
        rate, data = wavfile.read(path)

        assert rate == sample_rate, (
            f"{path}: expected {sample_rate} Hz, got {rate} Hz"
        )
        assert data.ndim == 1, f"{path}: expected mono audio, got shape {data.shape}"

        if data.dtype == np.int16:
            signal = data.astype(np.float32) / 32768.0
        elif np.issubdtype(data.dtype, np.floating):
            signal = data.astype(np.float32)
        else:
            raise ValueError(f"{path}: unsupported sample dtype {data.dtype}")

        clips.append(
            Clip(
                signal=signal,
                keyword=keyword,
                rel_path=row.rel_path,
                speaker_id=row.speaker_id,
                gender=row.gender,
                duration_s=row.duration_s,
                split=split,
            )
        )

    return clips
