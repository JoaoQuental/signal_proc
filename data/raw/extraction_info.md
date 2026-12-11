# Dataset extraction: `extraction_script.py`

This document describes how `extraction_script.py` builds the project dataset from the raw MLCommons Multilingual Spoken Words Corpus (MSWC) downloads. It covers inputs, processing steps, outputs, metadata, and design decisions.

## 1. Purpose

Select the recordings of the target vocabulary from the English MSWC subset, convert them to a uniform audio format, organise them into the train / validation / test splits already defined by the dataset authors, and produce a metadata table describing every extracted clip.

## 2. Inputs

Both files are in `data/raw/`.

| File | Contents |
|---|---|
| `splits.tar.gz` | `en_train.csv`, `en_dev.csv`, `en_test.csv`, `en_splits.csv` (all three splits combined) and `version.txt`. The script uses `en_splits.csv`. |
| `audio.tar.gz` | The complete English corpus as 48 kHz `.opus` files, organised as `en/clips/<word>/common_voice_en_<id>.opus`. |

### Structure of `en_splits.csv`

| Column | Meaning |
|---|---|
| `SET` | `TRAIN`, `DEV` or `TEST` |
| `LINK` | Path of the clip relative to `en/clips/`, e.g. `zero/common_voice_en_123.opus` |
| `WORD` | Spoken word (classification label) |
| `VALID` | `True` / `False`, whether the sample is considered valid by the dataset authors |
| `SPEAKER` | Anonymised speaker hash (can be `NA` for invalid samples) |
| `GENDER` | `MALE`, `FEMALE`, `OTHER` or `NAN` |

The original dataset provides **no** sample-rate column, split column, or original-source path. These are derived or replaced in the output metadata (see section 5).

## 3. Target vocabulary

| Group | Words |
|---|---|
| **Tier 1** | zero, one, two, three, four, five, six, seven, eight, nine, point, negative, plus, minus, times, divide, power, clear, undo |
| **Complement** | divided, by, to, the, of, oh |
| **Tier 2** | ten, eleven, twelve, thirteen, fourteen, fifteen, sixteen, seventeen, eighteen, nineteen, twenty, thirty, forty, fifty, sixty, seventy, eighty, ninety, hundred, thousand, million, billion, and, a |

Tier 1 is the focus of the project. Tier 2 is extracted as well so it is available if time allows. Not every word is guaranteed to exist in the English corpus, or to have enough clips; the script prints a coverage table so this can be checked after extraction.

## 4. Processing steps

1. **Read split metadata.** `en_splits.csv` is read straight from `splits.tar.gz`. Rows are kept only if their word is in the target vocabulary. Rows with `VALID=False` are discarded unless `--include-invalid` is given.
2. **Stream the audio archive.** `audio.tar.gz` is read once, sequentially. Only clips whose path matches a selected row are extracted into memory; everything else is skipped.
3. **Convert.** Each selected clip is decoded with `ffmpeg` and written as **16 kHz, mono, 16-bit PCM `.wav`**. Conversion runs in parallel across CPU cores.
4. **Organise.** Output goes to `data/dataset/<split>/<word>/<original_name>.wav`. The `DEV` split is stored as `validation`.
5. **Write metadata.** One row per extracted clip is written to `data/metadata/dataset_info.csv`.
6. **Report.** A table of clip counts per word and split is printed, flagging words with no clips or fewer than 100.

## 5. Output

### Folder structure

```
data/
├── raw/
│   ├── audio.tar.gz
│   ├── splits.tar.gz
│   └── extraction_script.py
├── dataset/
│   ├── train/
│   │   ├── zero/
│   │   │   ├── common_voice_en_XXXXXXXX.wav
│   │   │   └── ...
│   │   ├── one/
│   │   └── ...
│   ├── validation/
│   │   └── (same word folders)
│   └── test/
│       └── (same word folders)
└── metadata/
    └── dataset_info.csv
```

Original Common Voice file names are kept (instead of renumbering) so every clip stays traceable to its source.

### Metadata: `data/metadata/dataset_info.csv`

| Column | Description | Origin |
|---|---|---|
| `file` | Output file name (`.wav`) | Derived from `LINK` |
| `keyword` | Spoken word (classification label) | `WORD` |
| `speaker_id` | Speaker identifier | `SPEAKER` |
| `gender` | Speaker gender | `GENDER` |
| `is_valid` | Validity flag from the original dataset | `VALID` |
| `split` | `train`, `validation` or `test` | `SET` (`DEV` renamed to `validation`) |
| `tier` | `tier1`, `complement` or `tier2` | Defined by the script |
| `sample_rate` | Sample rate of the saved file (16000 Hz) | Fixed by conversion |
| `orig_sample_rate` | Sample rate of the source clip (48000 Hz) | Fixed property of the opus release |
| `duration_s` | Duration of the saved clip in seconds | Measured from the `.wav` |
| `rel_path` | Path relative to `data/dataset/` | Derived |
| `archive_path` | Path of the source clip inside `audio.tar.gz` | `LINK` prefixed with `en/clips/` |

`archive_path` replaces the originally planned `original_path` column: the dataset does not store a link to an external MLCommons location, only the path inside the archive.

## 6. Usage

Requirements: Python 3 (standard library only) and `ffmpeg` on the PATH (`sudo apt install ffmpeg`).

```bash
# quick test with a few clips per word
python data/raw/extraction_script.py --limit-per-word 20

# full extraction
python data/raw/extraction_script.py
```

A test run still reads the entire audio archive, but it verifies paths, decoding and the CSV before the full run. Delete the test output (`rm -rf data/dataset/*`) before running the full extraction.

| Option | Effect |
|---|---|
| `--include-invalid` | Keep clips with `VALID=False` |
| `--limit-per-word N` | Extract at most N clips per word (testing) |
| `--workers N` | Number of parallel conversion workers (default: CPU count) |
| `--raw-dir`, `--dataset-dir`, `--metadata-csv` | Override default paths |

## 7. Design decisions and notes

- **Splits are the dataset authors' own** and are not re-drawn. The MSWC splits are separated by speaker, which avoids speaker leakage between train, validation and test.
- **Invalid clips are excluded by default**, so models are trained and evaluated on samples the dataset authors consider valid. The flag is kept in the metadata either way.
- **Clips are not padded or trimmed.** Clips are nominally one second long; normalising length is left to the preprocessing stage so that windowing choices can be studied as part of the research questions.
- **Resampling to 16 kHz** matches the project specification and reduces computation for feature extraction.
- **Coverage must be checked.** Words with very few clips (the report flags fewer than 100) may need to be dropped, merged, or supplemented with own recordings.

## 8. Extraction results

| Word | Tier | Train | Valid | Test | Total | Notes |
|:--|:--|--:|--:|--:|--:|:--|
| zero | tier1 | 1747 | 219 | 219 | 2185 |  |
| one | tier1 | 25926 | 3243 | 3243 | 32412 |  |
| two | tier1 | 18475 | 2311 | 2311 | 23097 |  |
| three | tier1 | 9579 | 1199 | 1199 | 11977 |  |
| four | tier1 | 5743 | 719 | 719 | 7181 |  |
| five | tier1 | 5153 | 645 | 645 | 6443 |  |
| six | tier1 | 3846 | 482 | 482 | 4810 |  |
| seven | tier1 | 3388 | 424 | 424 | 4236 |  |
| eight | tier1 | 2709 | 339 | 339 | 3387 |  |
| nine | tier1 | 2593 | 325 | 325 | 3243 |  |
| point | tier1 | 2653 | 333 | 333 | 3319 |  |
| negative | tier1 | 359 | 45 | 45 | 449 |  |
| plus | tier1 | 123 | 16 | 16 | 155 |  |
| minus | tier1 | 24 | 3 | 3 | 30 | few |
| times | tier1 | 2527 | 317 | 317 | 3161 |  |
| divide | tier1 | 80 | 11 | 11 | 102 |  |
| power | tier1 | 1982 | 249 | 249 | 2480 |  |
| clear | tier1 | 1344 | 168 | 169 | 1681 |  |
| undo | tier1 | 54 | 7 | 7 | 68 | few |
| divided | complement | 573 | 72 | 72 | 717 |  |
| by | complement | 0 | 0 | 0 | 0 | MISSING |
| to | complement | 0 | 0 | 0 | 0 | MISSING |
| the | complement | 14120 | 1768 | 1769 | 17657 |  |
| of | complement | 0 | 0 | 0 | 0 | MISSING |
| oh | complement | 0 | 0 | 0 | 0 | MISSING |
| ten | tier2 | 1731 | 217 | 217 | 2165 |  |
| eleven | tier2 | 461 | 58 | 58 | 577 |  |
| twelve | tier2 | 552 | 69 | 69 | 690 |  |
| thirteen | tier2 | 236 | 30 | 30 | 296 |  |
| fourteen | tier2 | 251 | 32 | 32 | 315 |  |
| fifteen | tier2 | 240 | 31 | 31 | 302 |  |
| sixteen | tier2 | 232 | 29 | 29 | 290 |  |
| seventeen | tier2 | 261 | 33 | 33 | 327 |  |
| eighteen | tier2 | 287 | 36 | 36 | 359 |  |
| nineteen | tier2 | 369 | 47 | 47 | 463 |  |
| twenty | tier2 | 2207 | 278 | 278 | 2763 |  |
| thirty | tier2 | 1152 | 144 | 145 | 1441 |  |
| forty | tier2 | 260 | 33 | 33 | 326 |  |
| fifty | tier2 | 818 | 103 | 103 | 1024 |  |
| sixty | tier2 | 443 | 56 | 56 | 555 |  |
| seventy | tier2 | 119 | 15 | 15 | 149 |  |
| eighty | tier2 | 185 | 24 | 24 | 233 |  |
| ninety | tier2 | 287 | 37 | 37 | 361 |  |
| hundred | tier2 | 1911 | 239 | 238 | 2388 |  |
| thousand | tier2 | 1026 | 128 | 129 | 1283 |  |
| million | tier2 | 536 | 67 | 67 | 670 |  |
| billion | tier2 | 100 | 13 | 13 | 126 |  |
| and | tier2 | 93290 | 11666 | 11667 | 116623 |  |
| a | tier2 | 0 | 0 | 0 | 0 | MISSING |
| **TOTAL** | | **209952** | **26280** | **26284** | **262516** | |
