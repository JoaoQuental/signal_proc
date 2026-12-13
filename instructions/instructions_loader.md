# Task: start the `spoken_calc.ipynb` notebook with a reusable data loader

## Context
I'm building a spoken calculator (word recognition with signal processing). The dataset is already on disk, as 16 kHz, mono, 16-bit PCM `.wav` clips, one folder per word, already split by speaker into train / validation / test. This is the first step of the notebook. Everything later (preprocessing, features, classifier) will reuse the loader, so keep it clean, general and well documented.

Do **only** what is described here. Do not add preprocessing, features or models yet.

## Data layout
```
data/
├── dataset/
│   ├── train/<word>/common_voice_en_XXXX.wav
│   ├── validation/<word>/...
│   └── test/<word>/...
└── metadata/
    └── dataset_info.csv
```

`dataset_info.csv` has one row per clip, with these columns: `file`, `keyword`, `speaker_id`, `gender`, `is_valid`, `split`, `tier`, `sample_rate`, `orig_sample_rate`, `duration_s`, `rel_path`, `archive_path`.

- `rel_path` is relative to `data/dataset/` (e.g. `train/zero/common_voice_en_123.wav`).
- `split` in the CSV is `train`, `validation` or `test`.
- `speaker_id` can be missing (NaN) for some rows.

## Notebook structure
1. **First code cell**, exactly this and nothing else:
   ```python
   TIER1 = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "point", "negative", "plus", "minus", "times", "divide", "power", "clear", "undo"]
   ```
2. A cell with imports and the constants (default paths, sample rate = 16000).
3. A cell with the loader (described below).
4. A cell with sanity checks (described below).

## The loader

Signature:
```python
def load_clips(keyword, split="train", quantity=100, seed="non_random",
               csv_path="data/metadata/dataset_info.csv", data_dir="data/dataset"):
```

**Returns:** a list of tuples with exactly these fields, in this order:
```
(signal, keyword, rel_path, speaker_id, gender, duration_s, split)
```
Use a `collections.namedtuple` named `Clip` so fields can be accessed by name, while it still behaves as a plain tuple.

### Parameters
- `keyword`: one word from `TIER1`. Raise a clear `ValueError` if it is not in `TIER1`.
- `split`: `"train"`, `"valid"` or `"test"`. The CSV calls the middle one `"validation"`, so map `"valid"` to `"validation"` internally. Return the user-facing value you were given in the `split` field. Raise `ValueError` for anything else.
- `quantity`: maximum number of clips to return. If fewer are available, return all of them and print a short warning with the word, split, requested and available counts. Do not raise.
- `seed`: `"non_random"` or `"random"` (see below). Raise `ValueError` for anything else.
- `csv_path`, `data_dir`: paths to the metadata CSV and the dataset root.

### Which rows are candidates
Rows where `keyword` matches, `split` matches, and `is_valid` is true. Read the CSV once and cache it (for example a module-level cache or `functools.lru_cache`) so that repeated calls are fast.

### Selection logic: speaker diversity
Select clips so that **speakers are not repeated until every available speaker for that word and split has been used once** (round-robin over speakers):

1. Group the candidate rows by `speaker_id`. Rows with a missing `speaker_id` go in a single group called `"unknown"`.
2. Round 1: take one clip from each speaker. Round 2: take a second clip from each speaker that still has clips. And so on, until `quantity` clips are collected or all clips are used.

### `seed="non_random"` (deterministic)
- No randomness at all. The same inputs must always give exactly the same output, in the same order, across calls and across kernel restarts.
- Order candidate rows by `rel_path` (a stable sort), group by speaker keeping the order of first appearance, then go sequentially through the round-robin described above.

### `seed="random"`
- Same round-robin speaker logic, but the order of the speakers and the order of the clips inside each speaker are shuffled randomly.
- Also accept an `int` as `seed` for a reproducible random selection (`random.Random(seed)` or `np.random.default_rng(seed)`). `"non_random"` and `"random"` remain the two main modes.

### Audio loading
- Path: `os.path.join(data_dir, rel_path)`.
- Read with `scipy.io.wavfile.read`. Assert the sample rate is 16000 and the audio is mono (1-D).
- Convert `int16` to `float32` and normalise to [-1.0, 1.0] by dividing by 32768.0.
- Do **not** pad, trim, resample or otherwise process the signal. Clips are not guaranteed to have exactly 16000 samples.
- `duration_s`, `speaker_id`, `gender`, `rel_path`: take them from the CSV, do not recompute them. Return a missing `speaker_id` as it is in the CSV.

## Helper for all words
Also write a small helper that calls the loader for several words:
```python
def load_all(keywords=TIER1, **kwargs):
    """Returns {keyword: [Clip, ...]} using load_clips for each keyword."""
```

## Sanity checks (last cell)
Run and print the results of these checks. They are quick checks, not a test framework:
1. `load_clips("zero")` returns 100 items, each with 7 fields, the signal being a 1-D `float32` array with values in [-1, 1].
2. Calling `load_clips("zero")` twice with the default seed gives identical `rel_path` lists in the same order.
3. In the non-random mode, the first N clips of a word come from N different speakers, where N = min(quantity, number of distinct speakers in that train set).
4. `load_clips("minus", split="train", quantity=100)` returns only the available clips (24 expected) and prints the warning.
5. Two calls with `seed="random"` give different selections (with overwhelming probability).
6. `split="valid"` works, and the returned `split` field is `"valid"`.
7. Print a table with, for each word in `TIER1`, the number of clips returned for train with `quantity=100`, and the number of distinct speakers.

## Expected counts in the CSV (train / valid / test), for reference
| word | train | valid | test |
|:--|--:|--:|--:|
| zero | 1747 | 219 | 219 |
| one | 25926 | 3243 | 3243 |
| two | 18475 | 2311 | 2311 |
| three | 9579 | 1199 | 1199 |
| four | 5743 | 719 | 719 |
| five | 5153 | 645 | 645 |
| six | 3846 | 482 | 482 |
| seven | 3388 | 424 | 424 |
| eight | 2709 | 339 | 339 |
| nine | 2593 | 325 | 325 |
| point | 2653 | 333 | 333 |
| negative | 359 | 45 | 45 |
| plus | 123 | 16 | 16 |
| minus | 24 | 3 | 3 |
| times | 2527 | 317 | 317 |
| divide | 80 | 11 | 11 |
| power | 1982 | 249 | 249 |
| clear | 1344 | 168 | 169 |
| undo | 54 | 7 | 7 |

## Code quality
- Docstrings for the loader and the helper (parameters, return format, selection behaviour).
- Short comments only where the logic is not obvious (the round-robin part).
- No hard-coded absolute paths. Everything is configurable through the parameters.
- When you finish, summarise briefly what you built and anything you assumed.