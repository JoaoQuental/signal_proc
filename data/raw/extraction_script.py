#!/usr/bin/env python3
"""
extraction_script.py

Extracts the words needed for the spoken calculator from the MLCommons
Multilingual Spoken Words Corpus (English) and organises them as:

    data/dataset/{train,validation,test}/<word>/<common_voice_en_ID>.wav
    data/metadata/dataset_info.csv

Inputs (in data/raw/):
    splits.tar.gz  -> en_splits.csv  (columns: SET, LINK, WORD, VALID, SPEAKER, GENDER)
    audio.tar.gz   -> en/clips/<word>/<common_voice_en_ID>.opus  (48 kHz opus)

Each selected clip is decoded and resampled to 16 kHz mono 16-bit PCM wav.
Requires ffmpeg on the PATH. Standard library only.

Usage:
    python data/raw/extraction_script.py                      # full run
    python data/raw/extraction_script.py --limit-per-word 20  # quick test run
    python data/raw/extraction_script.py --include-invalid    # keep VALID=False clips
"""

import argparse
import csv
import io
import os
import shutil
import subprocess
import sys
import tarfile
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
TIER1 = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "point", "negative", "plus", "minus", "times", "divide", "power",
    "clear", "undo",
]
COMPLEMENT = ["divided", "by", "to", "the", "of", "oh"]
TIER2 = [
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
    "billion", "and", "a",
]

WORD_TIER = {}
for _w in TIER1:
    WORD_TIER[_w] = "tier1"
for _w in COMPLEMENT:
    WORD_TIER[_w] = "complement"
for _w in TIER2:
    WORD_TIER[_w] = "tier2"

SPLIT_MAP = {"TRAIN": "train", "DEV": "validation", "TEST": "test"}
SPLIT_ORDER = ["train", "validation", "test"]

SPLITS_CSV_NAME = "en_splits.csv"
CLIPS_PREFIX = "en/clips/"
TARGET_SR = 16000
ORIG_SR = 48000  # opus version of MSWC
BATCH_SIZE = 256

META_COLUMNS = [
    "file", "keyword", "speaker_id", "gender", "is_valid", "split", "tier",
    "sample_rate", "orig_sample_rate", "duration_s", "rel_path", "archive_path",
]


# --------------------------------------------------------------------------- #
# Step 1: read the split metadata and keep only the wanted words
# --------------------------------------------------------------------------- #
def load_wanted(splits_tar: Path, include_invalid: bool, limit_per_word):
    """Return {LINK: info_dict} for every clip we want to extract."""
    wanted = {}
    per_word = Counter()
    skipped_invalid = Counter()

    with tarfile.open(splits_tar, "r:gz") as tf:
        member = tf.extractfile(SPLITS_CSV_NAME)
        if member is None:
            sys.exit(f"ERROR: {SPLITS_CSV_NAME} not found in {splits_tar}")
        reader = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8", newline=""))
        for row in reader:
            word = row["WORD"].strip().lower()
            if word not in WORD_TIER:
                continue
            split = SPLIT_MAP.get(row["SET"].strip().upper())
            if split is None:
                continue
            is_valid = row["VALID"].strip().lower() == "true"
            if not is_valid and not include_invalid:
                skipped_invalid[word] += 1
                continue
            if limit_per_word is not None and per_word[word] >= limit_per_word:
                continue
            per_word[word] += 1
            wanted[row["LINK"].strip()] = {
                "keyword": word,
                "speaker_id": row["SPEAKER"].strip(),
                "gender": row["GENDER"].strip(),
                "is_valid": is_valid,
                "split": split,
                "tier": WORD_TIER[word],
                "archive_path": CLIPS_PREFIX + row["LINK"].strip(),
            }
    return wanted, skipped_invalid


# --------------------------------------------------------------------------- #
# Step 2: decode opus -> 16 kHz mono wav
# --------------------------------------------------------------------------- #
def convert(job):
    """Decode one clip. job = (info, opus_bytes, out_path). Returns (info, out_path, duration|None)."""
    info, data, out_path = job
    try:
        if not out_path.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", "pipe:0",
                 "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(out_path)],
                input=data, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
        with wave.open(str(out_path), "rb") as w:
            duration = w.getnframes() / w.getframerate()
        return info, out_path, round(duration, 4)
    except Exception as exc:  # decoding failure: report it, do not crash the whole run
        print(f"  [warn] failed {info['archive_path']}: {exc}", file=sys.stderr)
        if out_path.exists():
            out_path.unlink()
        return info, out_path, None


def run_extraction(audio_tar: Path, wanted: dict, dataset_dir: Path, workers: int):
    rows = []
    failed = 0
    seen = set()
    batch = []

    def flush(pool):
        nonlocal failed
        for info, out_path, duration in pool.map(convert, batch):
            if duration is None:
                failed += 1
                continue
            rows.append({
                "file": out_path.name,
                "keyword": info["keyword"],
                "speaker_id": info["speaker_id"],
                "gender": info["gender"],
                "is_valid": info["is_valid"],
                "split": info["split"],
                "tier": info["tier"],
                "sample_rate": TARGET_SR,
                "orig_sample_rate": ORIG_SR,
                "duration_s": duration,
                "rel_path": f"{info['split']}/{info['keyword']}/{out_path.name}",
                "archive_path": info["archive_path"],
            })
        batch.clear()
        print(f"  processed {len(rows)} clips ...", flush=True)

    print(f"Streaming {audio_tar.name} (single pass, this takes a while) ...")
    with tarfile.open(audio_tar, "r|gz") as tf, ThreadPoolExecutor(max_workers=workers) as pool:
        for m in tf:
            if not m.isfile() or not m.name.startswith(CLIPS_PREFIX):
                continue
            link = m.name[len(CLIPS_PREFIX):]
            info = wanted.get(link)
            if info is None:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            seen.add(link)
            stem = Path(link).stem
            out_path = dataset_dir / info["split"] / info["keyword"] / f"{stem}.wav"
            batch.append((info, f.read(), out_path))
            if len(batch) >= BATCH_SIZE:
                flush(pool)
        if batch:
            flush(pool)

    missing_audio = len(wanted) - len(seen)
    return rows, failed, missing_audio


# --------------------------------------------------------------------------- #
# Step 3: write metadata + coverage report
# --------------------------------------------------------------------------- #
def write_metadata(rows, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["split"], r["keyword"], r["file"]))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=META_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_report(rows, skipped_invalid):
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["keyword"]][r["split"]] += 1

    print("\n" + "=" * 62)
    print(f"{'word':<10}{'tier':<12}{'train':>8}{'valid.':>8}{'test':>8}{'total':>8}")
    print("-" * 62)
    ordered = TIER1 + COMPLEMENT + TIER2
    for w in ordered:
        c = counts[w]
        total = sum(c.values())
        flag = "   <-- MISSING" if total == 0 else ("   <-- few" if total < 100 else "")
        print(f"{w:<10}{WORD_TIER[w]:<12}{c['train']:>8}{c['validation']:>8}{c['test']:>8}{total:>8}{flag}")
    print("-" * 62)
    totals = Counter(r["split"] for r in rows)
    print(f"{'TOTAL':<22}{totals['train']:>8}{totals['validation']:>8}{totals['test']:>8}{len(rows):>8}")
    if skipped_invalid:
        print(f"\nSkipped {sum(skipped_invalid.values())} clips with VALID=False "
              f"(use --include-invalid to keep them).")


# --------------------------------------------------------------------------- #
def main():
    here = Path(__file__).resolve().parent          # data/raw
    data_dir = here.parent                          # data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=here)
    ap.add_argument("--dataset-dir", type=Path, default=data_dir / "dataset")
    ap.add_argument("--metadata-csv", type=Path, default=data_dir / "metadata" / "dataset_info.csv")
    ap.add_argument("--include-invalid", action="store_true", help="keep clips with VALID=False")
    ap.add_argument("--limit-per-word", type=int, default=None, help="cap clips per word (for quick tests)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ERROR: ffmpeg not found. Install it (e.g. `sudo apt install ffmpeg`).")

    splits_tar = args.raw_dir / "splits.tar.gz"
    audio_tar = args.raw_dir / "audio.tar.gz"
    for p in (splits_tar, audio_tar):
        if not p.exists():
            sys.exit(f"ERROR: {p} not found")

    print("Reading split metadata ...")
    wanted, skipped_invalid = load_wanted(splits_tar, args.include_invalid, args.limit_per_word)
    print(f"  {len(wanted)} clips selected for {len(WORD_TIER)} words.")

    rows, failed, missing_audio = run_extraction(audio_tar, wanted, args.dataset_dir, args.workers)

    write_metadata(rows, args.metadata_csv)
    print_report(rows, skipped_invalid)

    print(f"\nMetadata written to: {args.metadata_csv}")
    if missing_audio:
        print(f"Note: {missing_audio} clips listed in the CSV were not found in the audio archive.")
    if failed:
        print(f"Note: {failed} clips failed to decode (see warnings above).")


if __name__ == "__main__":
    main()