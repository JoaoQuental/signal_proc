"""
instructions:
create a script that generates clips from the existing clips in the /dataset/train/ directory for thw words:
divide, minus, negative, plus (and place them in teh already created folders in /extra/train/ )

also for each generated clip complete the metadata file  in /extra/dataset_info[extra].csv with teh columns:
file (the generated file name),keyword (the word),speaker_id (the same speaker as the orginal word),gender(the same as the original word),is_valid(always valid),split(the same as the original word - will only be train),tier(the same as the original word),duration_s (the same as the original word),rel_path (the path to th e clip)

to complete the metadata file you will need to read the original metadata file in data/metadata/dataset_info.csv and extract the information for each generated clip based on the original clip it was generated from.

the script will generate clips by applying the following transformations to the original clips:
1. Change the speed of the audio clip by a random factor in [0.75, 0.9] in speed factor and another time by a random factor in [1.1, 1.25] in speed factor (so each original clip will generate two new clips with different speed changes)
[check]
2. Change the pitch of the audio clip by a random factor in [1, 2] of semitones and another time by a random factor in [-2, -1] in semitones (so each original clip will generate two new clips with different pitch changes)
[check]
3. then do step 1. and to each of the clips apply step 2. (so each original clip will generate a total of 8 new clips: 2 from pitch changes, 2 from speed changes, and 4  from pitch + speed changes)

in each [check] that happens after each type of transformation it is to check if the total clips for each word has reached the needed amount, and stop there if it has, otherwise continue to the next transformation.
each word needs the follwing amount of clips generated:
negative - needs 141 more clips (to reach 500)
plus - needs 377 more clips (to reach 500)
minus - needs 476 more clips (to reach 500)
divide - needs 420 more clips (to reach 500)



(no worries if the total clips for each word exceeds 500, just make sure to generate at least the required amount of clips for each word)
(also no worries if after all the transformation the total clips does not reach 500, we wil just use the clips that were generated and not worry about it)
"""

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import istft, resample, stft

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent
DEFAULT_TRAIN_DIR = DATA_DIR / "dataset" / "train"
DEFAULT_METADATA = DATA_DIR / "metadata" / "dataset_info.csv"
DEFAULT_OUT_DIR = SCRIPT_DIR / "train"
DEFAULT_OUT_METADATA = SCRIPT_DIR / "dataset_info[extra].csv"

WORDS = ["divide", "minus", "negative", "plus"]
# How many NEW clips are still needed for each word (to reach 500 total).
NEEDED = {
    "negative": 141,
    "plus": 377,
    "minus": 476,
    "divide": 420,
}

META_COLUMNS = [
    "file",
    "keyword",
    "speaker_id",
    "gender",
    "is_valid",
    "split",
    "tier",
    "duration_s",
    "rel_path",
]

# Stage suffixes for generated files: <original_stem>__<stage>.wav
PITCH_SUFFIXES = ["pitch1", "pitch2"]
SPEED_SUFFIXES = ["speed1", "speed2"]


# ---------------------------------------------------------------------------
# Audio helpers (pure numpy/scipy, no external audio libraries required)
# ---------------------------------------------------------------------------
def read_wav(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = max(abs(info.min), info.max)
        audio = data.astype(np.float32) / float(scale)
    else:
        audio = data.astype(np.float32)
    return sr, audio


def write_wav(path, sr, audio):
    audio = np.clip(audio, -1.0, 1.0)
    data = np.round(audio * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, data)


def _wrap_phase(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def time_stretch(y, rate, sr, nperseg=1024, hop=256):
    """Change the speed/duration of y by `rate` (using a phase vocoder).

    rate > 1 -> longer/slower, rate < 1 -> shorter/faster. Pitch is preserved.
    """
    if len(y) == 0:
        return y.copy()
    y = np.asarray(y, dtype=np.float32)
    if len(y) < nperseg:
        y = np.pad(y, (0, nperseg - len(y)))

    noverlap = nperseg - hop
    _, _, Z = stft(
        y,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    n_frames = Z.shape[1]
    if n_frames < 2:
        return y.copy()

    # Output frame positions mapped back onto input frames.
    times = np.arange(0.0, n_frames - 1, 1.0 / rate, dtype=np.float64)
    frame_idx = np.minimum(times.astype(int), n_frames - 1)

    omega = 2.0 * np.pi * hop * np.arange(Z.shape[0]) / nperseg
    mags = np.abs(Z)
    angles = np.angle(Z)

    out = np.zeros((Z.shape[0], len(frame_idx)), dtype=np.complex128)
    phase = angles[:, 0].copy()
    out[:, 0] = mags[:, 0] * np.exp(1j * phase)
    prev_idx = 0
    last_advance = omega.copy()

    for i in range(1, len(frame_idx)):
        idx = int(frame_idx[i])
        if idx > prev_idx:
            delta = idx - prev_idx
            diff = angles[:, idx] - angles[:, prev_idx]
            last_advance = omega + _wrap_phase(diff - omega * delta) / delta
        phase = phase + last_advance

        t = times[i]
        i0 = int(t)
        frac = t - i0
        i1 = min(i0 + 1, n_frames - 1)
        mag = (1.0 - frac) * mags[:, i0] + frac * mags[:, i1]
        out[:, i] = mag * np.exp(1j * phase)
        prev_idx = idx

    _, y_out = istft(
        out,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
    )
    expected = max(1, int(round(len(y) * rate)))
    if len(y_out) > expected:
        y_out = y_out[:expected]
    elif len(y_out) < expected:
        y_out = np.pad(y_out, (0, expected - len(y_out)))
    return y_out.astype(np.float32)


def resample_to_length(y, target_len):
    if target_len <= 0:
        return y.copy()
    if len(y) == target_len:
        return y.copy()
    if len(y) == 0:
        return np.zeros(target_len, dtype=np.float32)
    return resample(y, target_len).astype(np.float32)


def pitch_shift(y, sr, semitones):
    """Shift pitch by `semitones` while preserving duration."""
    factor = 2.0 ** (semitones / 12.0)
    stretched = time_stretch(y, factor, sr)
    return resample_to_length(stretched, len(y))


def speed_change(y, sr, speed_factor):
    """Change playback speed by `speed_factor` (pitch preserved)."""
    rate = 1.0 / speed_factor
    return time_stretch(y, rate, sr)


# ---------------------------------------------------------------------------
# CSV / metadata helpers
# ---------------------------------------------------------------------------
def load_original_metadata(metadata_path, train_dir):
    """Return {word: [ {row, path}, ... ]} for train rows whose wav exists."""
    per_word = {w: [] for w in WORDS}
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with open(metadata_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = row.get("keyword", "").strip()
            split = row.get("split", "").strip()
            if word not in per_word or split != "train":
                continue
            filename = row.get("file", "").strip()
            if not filename:
                continue
            wav_path = train_dir / word / filename
            if not wav_path.exists():
                rel = row.get("rel_path", "").strip()
                alt = DATA_DIR / "dataset" / rel if rel else None
                if alt is not None and alt.exists():
                    wav_path = alt
                else:
                    continue
            per_word[word].append({"row": row, "path": wav_path})
    return per_word


def load_existing_extra_metadata(path):
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("file"):
                    rows.append({k: row.get(k, "") for k in META_COLUMNS})
    return rows


class MetadataWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.written = 0
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = open(self.path, "a", newline="", encoding="utf-8")
        if new_file:
            self._writer = csv.DictWriter(self._fh, fieldnames=META_COLUMNS)
            self._writer.writeheader()
        else:
            # Make sure we start on a fresh line if the file lacks a trailing newline.
            with open(self.path, "rb") as rfh:
                rfh.seek(-1, os.SEEK_END)
                if rfh.read(1) not in (b"\n", b"\r"):
                    self._fh.write("\n")
            self._writer = csv.DictWriter(self._fh, fieldnames=META_COLUMNS)
        self._fh.flush()

    def write_row(self, row):
        self._writer.writerow({k: row.get(k, "") for k in META_COLUMNS})
        self._fh.flush()
        self.written += 1

    def close(self):
        self._fh.close()


def make_meta_row(orig_row, word, out_filename, duration_s):
    return {
        "file": out_filename,
        "keyword": word,
        "speaker_id": orig_row.get("speaker_id", ""),
        "gender": orig_row.get("gender", ""),
        "is_valid": "True",
        "split": "train",
        "tier": orig_row.get("tier", ""),
        "duration_s": duration_s,
        # Path relative to the extra dataset root (extra/), mirroring the
        # original metadata convention (e.g. train/<word>/<file>).
        "rel_path": f"train/{word}/{out_filename}",
    }


def format_elapsed(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    if m:
        return f"{m:d}m{s:02d}s"
    return f"{s:d}s"


# ---------------------------------------------------------------------------
# Main generation logic
# ---------------------------------------------------------------------------
def generate_clips(
    train_dir,
    metadata_path,
    out_dir,
    out_metadata,
    seed=None,
    progress_every=25,
):
    rng = np.random.default_rng(seed)
    t_start = time.monotonic()

    train_dir = Path(train_dir)
    out_dir = Path(out_dir)
    out_metadata = Path(out_metadata)

    print(f"[start] train_dir={train_dir}")
    print(f"[start] metadata={metadata_path}")
    print(f"[start] output_dir={out_dir}")
    print(f"[start] output_metadata={out_metadata}")
    print(f"[start] targets (new clips needed)={NEEDED}", flush=True)

    originals_by_word = load_original_metadata(Path(metadata_path), train_dir)
    existing_rows = load_existing_extra_metadata(out_metadata)

    existing_count = {w: 0 for w in WORDS}
    existing_files = set()
    for row in existing_rows:
        word = row.get("keyword", "")
        if word in existing_count:
            existing_count[word] += 1
            existing_files.add((word, row.get("file", "")))

    writer = MetadataWriter(out_metadata)
    try:
        for word in WORDS:
            word_t0 = time.monotonic()
            word_dir = out_dir / word
            word_dir.mkdir(parents=True, exist_ok=True)

            originals = originals_by_word.get(word, [])
            already = existing_count[word]
            need = max(0, NEEDED[word] - already)
            generated_word = 0
            if need == 0:
                print(
                    f"[{word}] already has {already} extra clips "
                    f"(needed {NEEDED[word]}), skipping."
                )
                continue

            print(
                f"\n[{word}] originals={len(originals)} existing_extra={already} "
                f"still_needed={need}"
            )
            if not originals:
                print(f"[{word}] WARNING: no original train clips found; skipping.")
                continue

            meta_by_file = {o["row"].get("file", ""): o for o in originals}

            # -----------------------------------------------------------------
            # Step 1: speed changes (2 variants per original: [0.75,0.9], [1.1,1.25])
            # Generate for EVERY original clip first, then check the target.
            # -----------------------------------------------------------------
            stage_name = "step 1 speed"
            stage_t0 = time.monotonic()
            speed_clips = []  # (orig_info, out_path, out_filename)
            speed_count = 0

            for orig in originals:
                orig_row = orig["row"]
                stem = Path(orig_row["file"]).stem
                sr, audio = read_wav(orig["path"])

                for variant, speed_factor in (
                    ("speed1", float(rng.uniform(0.75, 0.9))),
                    ("speed2", float(rng.uniform(1.1, 1.25))),
                ):
                    out_filename = f"{stem}__{variant}.wav"
                    out_path = word_dir / out_filename
                    if (word, out_filename) in existing_files or out_path.exists():
                        continue

                    changed = speed_change(audio, sr, speed_factor)
                    write_wav(out_path, sr, changed)
                    writer.write_row(
                        make_meta_row(
                            orig_row, word, out_filename, len(changed) / sr
                        )
                    )
                    generated_word += 1
                    speed_count += 1
                    speed_clips.append((orig, out_path, out_filename))

                    if speed_count % progress_every == 0:
                        elapsed = time.monotonic() - stage_t0
                        total_elapsed = time.monotonic() - t_start
                        print(
                            f"[{word}] {stage_name}: {speed_count} clips generated "
                            f"(stage {format_elapsed(elapsed)}, total {format_elapsed(total_elapsed)})",
                            flush=True,
                        )

            print(
                f"[{word}] {stage_name} done: total extra now "
                f"{already + generated_word}/{NEEDED[word]} "
                f"(elapsed {format_elapsed(time.monotonic() - stage_t0)})"
            )
            if generated_word >= need:
                print(
                    f"[{word}] target reached after {stage_name}; "
                    f"stopping this word. Total time {format_elapsed(time.monotonic() - t_start)}"
                )
                continue

            # -----------------------------------------------------------------
            # Step 2: pitch changes (2 variants per original: +[1,2] and -[2,-1])
            # Generate for EVERY original clip first, then check the target.
            # -----------------------------------------------------------------
            stage_name = "step 2 pitch"
            stage_t0 = time.monotonic()
            pitch_count = 0

            for orig in originals:
                orig_row = orig["row"]
                stem = Path(orig_row["file"]).stem
                sr, audio = read_wav(orig["path"])

                for variant, semitones in (
                    ("pitch1", float(rng.uniform(1.0, 2.0))),
                    ("pitch2", float(rng.uniform(-2.0, -1.0))),
                ):
                    out_filename = f"{stem}__{variant}.wav"
                    out_path = word_dir / out_filename
                    if (word, out_filename) in existing_files or out_path.exists():
                        continue

                    shifted = pitch_shift(audio, sr, semitones)
                    write_wav(out_path, sr, shifted)
                    writer.write_row(
                        make_meta_row(
                            orig_row, word, out_filename, len(shifted) / sr
                        )
                    )
                    generated_word += 1
                    pitch_count += 1

                    if pitch_count % progress_every == 0:
                        elapsed = time.monotonic() - stage_t0
                        total_elapsed = time.monotonic() - t_start
                        print(
                            f"[{word}] {stage_name}: {pitch_count} clips generated "
                            f"(stage {format_elapsed(elapsed)}, total {format_elapsed(total_elapsed)})",
                            flush=True,
                        )

            print(
                f"[{word}] {stage_name} done: total extra now "
                f"{already + generated_word}/{NEEDED[word]} "
                f"(elapsed {format_elapsed(time.monotonic() - stage_t0)})"
            )
            if generated_word >= need:
                print(
                    f"[{word}] target reached after {stage_name}; "
                    f"stopping this word. Total time {format_elapsed(time.monotonic() - t_start)}"
                )
                continue

            # -----------------------------------------------------------------
            # Step 3: apply pitch changes to every speed-shifted clip
            # Generate for EVERY speed clip first, then check the target.
            # -----------------------------------------------------------------
            stage_name = "step 3 speed+pitch"
            stage_t0 = time.monotonic()

            # Also recover speed clips from previous runs (if resuming).
            known_speed_files = {p.name for _, p, _ in speed_clips}
            for row in existing_rows:
                if row.get("keyword") != word:
                    continue
                fname = row.get("file", "")
                if re.search(r"__speed[12]\.wav$", fname) and fname not in known_speed_files:
                    fpath = word_dir / fname
                    orig = meta_by_file.get(fname.split("__")[0] + ".wav")
                    if orig is not None and fpath.exists():
                        speed_clips.append((orig, fpath, fname))
                        known_speed_files.add(fname)

            combo_count = 0
            for orig, speed_path, speed_filename in speed_clips:
                orig_row = orig["row"]
                stem = Path(orig_row["file"]).stem
                speed_tag = Path(speed_filename).stem.split("__")[-1]
                sr, speed_audio = read_wav(speed_path)

                for variant, semitones in (
                    ("pitch1", float(rng.uniform(1.0, 2.0))),
                    ("pitch2", float(rng.uniform(-2.0, -1.0))),
                ):
                    out_filename = f"{stem}__{speed_tag}_{variant}.wav"
                    out_path = word_dir / out_filename
                    if (word, out_filename) in existing_files or out_path.exists():
                        continue

                    shifted = pitch_shift(speed_audio, sr, semitones)
                    write_wav(out_path, sr, shifted)
                    writer.write_row(
                        make_meta_row(
                            orig_row, word, out_filename, len(shifted) / sr
                        )
                    )
                    generated_word += 1
                    combo_count += 1

                    if combo_count % progress_every == 0:
                        elapsed = time.monotonic() - stage_t0
                        total_elapsed = time.monotonic() - t_start
                        print(
                            f"[{word}] {stage_name}: {combo_count} clips generated "
                            f"(stage {format_elapsed(elapsed)}, total {format_elapsed(total_elapsed)})",
                            flush=True,
                        )

            print(
                f"[{word}] {stage_name} done: total extra now "
                f"{already + generated_word}/{NEEDED[word]} "
                f"(elapsed {format_elapsed(time.monotonic() - stage_t0)})"
            )

            if generated_word >= need:
                status = "target reached"
            else:
                status = (
                    f"WARNING: only {already + generated_word}/{NEEDED[word]} "
                    f"clips available after all transformations"
                )
            print(
                f"[{word}] finished: {status} (word time "
                f"{format_elapsed(time.monotonic() - word_t0)})"
            )
    finally:
        writer.close()

    total_elapsed = time.monotonic() - t_start
    print(
        f"\n[done] wrote {writer.written} new rows in {format_elapsed(total_elapsed)}. "
        f"Metadata: {out_metadata}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate pitch/speed augmented clips and update metadata CSV."
    )
    parser.add_argument("--train-dir", default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--out-metadata", default=str(DEFAULT_OUT_METADATA))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print progress every N generated clips per stage (default: 25).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    generate_clips(
        train_dir=args.train_dir,
        metadata_path=args.metadata,
        out_dir=args.out_dir,
        out_metadata=args.out_metadata,
        seed=args.seed,
        progress_every=max(1, args.progress_every),
    )


if __name__ == "__main__":
    main()