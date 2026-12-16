#!/usr/bin/env python3
"""Download the project dataset and generate the extra training clips.

Run from any directory with:

    python full_dataset_download_script.py

The Google Drive archive contains the extracted ``dataset`` tree. The metadata
CSV is already part of the repository, so only WAV files from the three dataset
splits are copied into ``data/dataset``. Existing files are left untouched,
which allows an interrupted download/extraction to be resumed.
"""

import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_DATASET_DIR = DATA_DIR / "dataset"
METADATA_CSV = DATA_DIR / "metadata" / "dataset_info.csv"
DRIVE_FILE_ID = "165dCoOu_y-YQ7UljqWGvP8zSrAoty64l"
DRIVE_URL = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"
SPLITS = {"train", "validation", "test"}

# The path in the original setup instructions was from an older layout. Prefer
# the generator that is actually checked into this repository.
EXTRA_GENERATOR_CANDIDATES = (
    DATA_DIR / "extra" / "clip_generation_script.py",
    ROOT_DIR / "clip_generator" / "generate_extra_data.py",
)


def dataset_is_present(dataset_dir: Path) -> bool:
    """Return whether the three split directories contain extracted WAV data."""
    return all(
        (dataset_dir / split).is_dir()
        and any((dataset_dir / split).rglob("*.wav"))
        for split in SPLITS
    )


def _dataset_member_path(member_name: str):
    """Return a safe path relative to dataset/, or None for unrelated ZIP data."""
    member = PurePosixPath(member_name)
    if member.is_absolute() or ".." in member.parts:
        return None

    # Archives may store either dataset/train/... or train/... (possibly with
    # another enclosing directory such as project/data/dataset/).
    parts = member.parts
    split_index = next(
        (
            i + 1
            for i, part in enumerate(parts[:-1])
            if part == "dataset"
            and i + 1 < len(parts)
            and parts[i + 1] in SPLITS
        ),
        None,
    )
    if split_index is None and parts and parts[0] in SPLITS:
        split_index = 0
    if split_index is None or len(parts) <= split_index + 1:
        return None

    relative = PurePosixPath(*parts[split_index:])
    if relative.suffix.lower() != ".wav":
        return None
    return relative


def extract_dataset(zip_path: Path, dataset_dir: Path) -> int:
    """Extract only split WAVs from the ZIP, without overwriting existing files."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    found_splits = set()

    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            relative = _dataset_member_path(info.filename)
            if relative is None or info.is_dir():
                continue
            # Do not extract symlinks or anything other than regular files.
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                continue

            destination = dataset_dir.joinpath(*relative.parts)
            found_splits.add(relative.parts[0])
            if destination.exists():
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("wb") as target:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            copied += 1
            if copied % 1000 == 0:
                print(f"  extracted {copied:,} WAV files...", flush=True)

    if found_splits != SPLITS:
        missing = ", ".join(sorted(SPLITS - found_splits)) or "none"
        raise ValueError(
            "The downloaded ZIP does not contain WAV data for all expected "
            f"splits (missing: {missing}). Check the Google Drive archive."
        )
    return copied


def download_dataset(dataset_dir: Path) -> None:
    """Download the Google Drive ZIP to a temporary file and extract its WAVs."""
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "The Google Drive downloader is not installed. Run "
            "`python -m pip install -r requirements.txt` first."
        ) from exc

    print(f"Downloading the dataset from Google Drive into {dataset_dir} ...")
    with tempfile.TemporaryDirectory(prefix="spoken-calc-dataset-") as temp_dir:
        archive_path = Path(temp_dir) / "dataset.zip"
        result = gdown.download(
            url=DRIVE_URL,
            output=str(archive_path),
            quiet=False,
        )
        if result is None or not archive_path.is_file():
            raise RuntimeError(
                "Google Drive download failed. Check your internet connection "
                "and that the shared file is accessible."
            )
        if not zipfile.is_zipfile(archive_path):
            raise ValueError("The downloaded Google Drive file is not a valid ZIP.")

        print("Extracting dataset WAV files (the metadata CSV is not downloaded) ...")
        copied = extract_dataset(archive_path, dataset_dir)
        print(f"Dataset extraction complete ({copied:,} new WAV files).")


def find_extra_generator() -> Path:
    for candidate in EXTRA_GENERATOR_CANDIDATES:
        if candidate.is_file():
            return candidate
    expected = "\n".join(f"  - {path}" for path in EXTRA_GENERATOR_CANDIDATES)
    raise FileNotFoundError(
        "Could not find the extra-data generation script. Checked:\n" + expected
    )


def generate_extra_data(dataset_dir: Path) -> None:
    if not METADATA_CSV.is_file():
        raise FileNotFoundError(
            f"Dataset metadata is missing: {METADATA_CSV}\n"
            "The repository's dataset_info.csv must be present before generating "
            "extra clips."
        )

    generator = find_extra_generator()
    print(f"Generating extra training data with {generator} ...")
    subprocess.run(
        [
            sys.executable,
            str(generator),
            "--train-dir",
            str(dataset_dir / "train"),
            "--metadata",
            str(METADATA_CSV),
        ],
        cwd=ROOT_DIR,
        check=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Download the full dataset from Google Drive (if needed), then "
            "generate augmented extra training clips."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Dataset output directory (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help=(
            "Download/extract the archive again even if the dataset is present "
            "(existing WAV files are not overwritten)."
        ),
    )
    parser.add_argument(
        "--skip-extra",
        action="store_true",
        help="Download/extract the dataset without generating extra clips.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    dataset_dir = args.dataset_dir.expanduser().resolve()

    try:
        if args.force_download or not dataset_is_present(dataset_dir):
            download_dataset(dataset_dir)
        else:
            print(f"Dataset already present at {dataset_dir}; skipping download.")

        if not args.skip_extra:
            generate_extra_data(dataset_dir)
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
        zipfile.BadZipFile,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("All requested dataset steps are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
