# Spoken Calculator — Technical Audit

**Audit date:** 2026-12-14  
**Scope:** `src/`, `tests/`, `app.py`, `spoken_calc.ipynb`, `spoken_calc_training.ipynb`, `README.md`, and `data/raw/extraction_info.md`, checked against the prepared metadata and the saved model artifact.  
**Basis of findings:** Implemented code and actual outputs/artifacts, not the original development guide. The unit suite was also run during the audit.

---

## 1. Executive Summary

The project is a working, modular spoken-calculator prototype. The current state is:

- **Data extraction is complete.** `data/metadata/dataset_info.csv` contains 262,516 clips across 44 words, all reported as valid, 16 kHz mono WAV at about one second each. The counts match `data/raw/extraction_info.md`.
- **The EDA notebook runs and contains saved outputs.** It inspects a capped training sample (up to 100 clips for each of 19 Tier 1 words).
- **The training notebook runs and has a saved output/export.** It currently configures `MODEL_TYPE = "cnn"` over 17 Tier 1 words, using 7,086 capped training clips and 5,263 capped validation clips. The saved validation metrics are **accuracy 0.647** and **macro-F1 0.557**.
- **Only one model artifact is currently present:** `models/tier1_cnn.joblib`, a 55,843-byte CNN with 17 output classes and 13,521 parameters. It loads and predicts through `src/inference.py`.
- **The Streamlit dashboard is implemented** for live WAV upload/chaining, microphone recordings, silence segmentation, per-word playback/plots/predictions, calculator evaluation, and labeled validation/test evaluation.
- **All 28 unit tests pass** (`python -m unittest discover -s tests -v`, 1.76 s in the observed environment).

However, the audit found several important discrepancies and technical risks:

1. **The train/validation/test splits are not actually speaker-disjoint at the speaker-ID level**, despite `extraction_info.md` explicitly claiming speaker separation. Same-speaker clips appear across different splits on different words. In the capped training/validation selection used by the current model, 1,495 of 5,263 validation clips (28.4%) come from speakers also present in the capped training set. This is the most significant data/evaluation finding.
2. **Documentation and implementation have drifted apart.** `README.md` still describes an earlier folder structure; the training notebook excludes `clear` and `undo` while EDA/data include them; `clear` and `undo` are not supported by the calculator; and the training notebook's final markdown still says segmentation and microphone input are future work even though `app.py` implements them.
3. **The calculator has an uncaught arithmetic edge case:** `zero power negative one` raises `ZeroDivisionError`, not `ValueError`. The app only catches `ValueError` around evaluation, so such an expression could surface as an unhandled Streamlit error.
4. **The "majority-class" baseline in the training notebook is misleading** because the capped training classes tie at 500 clips and `Series.value_counts().idxmax()` resolves to `"zero"`, producing a 0.042 accuracy baseline on validation. That is not the actual validation majority class (several validation classes have 500 clips, which would give ≈0.095 accuracy).
5. **Evaluation is oracle-segmented and capped per class, not end-to-end.** The live dashboard uses segmentation and the calculator, but the labeled evaluation evaluates isolated clips loaded from folders with a fixed cap per class. No end-to-end utterance/segmentation accuracy is measured, and the held-out test split has no recorded evaluation in the notebook.
6. **The model has weak categories and systematic confusions.** `point` recall is only 0.063; `times` is 0.445; `five` is 0.546; `seven` is 0.568. Numbers and operators are confused with each other and with `point`/`minus`/`plus`/`power`.
7. **The artifact is ignored by Git** (`/models/` is in `.gitignore`) and no training metadata/hashes/metrics are stored inside it. A fresh checkout cannot run the dashboard until the training notebook is rerun.

---

## 2. Repository Structure and Environment

### 2.1 Actual top-level state

```text
spoken_calc/
├── app.py                         # Streamlit dashboard
├── audit.md                       # This audit
├── README.md
├── requirements.txt
├── Spoken Calculator – Project Development Guide.md
├── spoken_calc.ipynb              # EDA notebook (saved outputs)
├── spoken_calc_training.ipynb     # Training/export notebook (saved outputs)
├── src/
│   ├── __init__.py
│   ├── audio.py
│   ├── calculator.py
│   ├── dataset.py
│   ├── features.py
│   ├── inference.py
│   ├── models.py
│   └── preprocessing.py
├── tests/
│   ├── test_audio.py
│   ├── test_calculator.py
│   ├── test_features.py
│   ├── test_inference.py
│   └── test_models.py
├── models/
│   └── tier1_cnn.joblib
├── data/
│   ├── dataset/{train,validation,test}/<word>/*.wav
│   ├── metadata/
│   │   ├── dataset_info.csv       # 71 MB, 262,516 rows
│   │   └── summary.md
│   └── raw/
│       ├── audio.tar.gz           # ~33 GB
│       ├── splits.tar.gz          # ~743 MB
│       ├── extraction_info.md
│       └── extraction_script.py
└── context/                       # Course/spec background material
```

### 2.2 Dependencies

`requirements.txt` declares minimum versions, not exact pins:

```text
numpy>=2.3
pandas>=2.3
scipy>=1.16
scikit-learn>=1.9
torch>=2.0
matplotlib>=3.10
ipython>=9.0
ipywidgets>=8.1
ipykernel>=6.29
streamlit>=1.39
```

Observed execution environment (notebook kernel is `.venv (3.14.4)`):

- Python 3.14.4
- NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1
- scikit-learn 1.10.0, joblib 1.6.0
- PyTorch 2.15.0
- Matplotlib 3.11.2, Streamlit 1.68.0
- IPython 9.19.1, ipywidgets 8.1.9, ipykernel 7.4.0

Technical notes:

- `joblib` is imported directly by `src/inference.py` and the training notebook, but is not listed explicitly in `requirements.txt`; it currently arrives transitively through scikit-learn.
- There is no lockfile, so future installs can differ from the versions used to produce the saved notebook outputs and artifact.
- `torch` is a mandatory dependency in `requirements.txt` even though only the CNN option uses PyTorch; the Random Forest and MLP paths would not require it.
- `.gitignore` excludes `/models/`, `/data/dataset/`, and the large raw archives. This keeps the repository small, but means `models/tier1_cnn.joblib` is not part of a fresh clone.

---

## 3. Dataset and Metadata

### 3.1 Extraction pipeline (from `data/raw/extraction_info.md`)

The extraction script builds the dataset from the English split of the MLCommons Multilingual Spoken Words Corpus (MSWC):

1. Reads `en_splits.csv` from `splits.tar.gz`.
2. Keeps only target-vocabulary words and, by default, `VALID=True` rows.
3. Streams `audio.tar.gz` (`en/clips/<word>/common_voice_en_<id>.opus`) once.
4. Converts selected clips with `ffmpeg` to **16 kHz, mono, 16-bit PCM WAV**.
5. Writes them under `data/dataset/<split>/<word>/<original_name>.wav`, mapping `DEV` to `validation`.
6. Writes one metadata row per clip to `data/metadata/dataset_info.csv`.

The dataset was extracted without `--include-invalid`, so all saved rows have `is_valid=True`.

### 3.2 Actual metadata verification

The actual CSV has 12 columns and **262,516 rows**:

```text
file, keyword, speaker_id, gender, is_valid, split, tier,
sample_rate, orig_sample_rate, duration_s, rel_path, archive_path
```

Verified properties:

| Property | Observed value |
|---|---|
| Splits | `train`: 209,952; `validation`: 26,280; `test`: 26,284 |
| Tiers | `tier1`: 110,416; `complement`: 18,374; `tier2`: 133,726 |
| Words present | 44 |
| `is_valid` | 262,516 `True` rows, 0 `False` rows |
| `sample_rate` | always 16,000 |
| `orig_sample_rate` | always 48,000 |
| Duration | min 0.968 s, mean 0.999967 s, max 1.0 s |
| Missing `speaker_id` | 0 |
| `gender` | `NAN`: 125,885 (48.0%); `MALE`: 102,392; `FEMALE`: 30,830; `OTHER`: 3,409 |

The metadata uses the literal string `NAN` for unknown gender (it is read as a normal string rather than a missing value by default). The EDA's `unknown` counts capture this by checking membership in `{MALE, FEMALE, OTHER}`.

### 3.3 Vocabulary coverage and class imbalance

All 19 planned Tier 1 words are present, but several are severely under-resourced:

| Word | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| zero | 1,747 | 219 | 219 | 2,185 |
| one | 25,926 | 3,243 | 3,243 | 32,412 |
| two | 18,475 | 2,311 | 2,311 | 23,097 |
| three | 9,579 | 1,199 | 1,199 | 11,977 |
| four | 5,743 | 719 | 719 | 7,181 |
| five | 5,153 | 645 | 645 | 6,443 |
| six | 3,846 | 482 | 482 | 4,810 |
| seven | 3,388 | 424 | 424 | 4,236 |
| eight | 2,709 | 339 | 339 | 3,387 |
| nine | 2,593 | 325 | 325 | 3,243 |
| point | 2,653 | 333 | 333 | 3,319 |
| negative | 359 | 45 | 45 | 449 |
| plus | 123 | 16 | 16 | 155 |
| **minus** | **24** | **3** | **3** | **30** |
| times | 2,527 | 317 | 317 | 3,161 |
| **divide** | **80** | **11** | **11** | **102** |
| power | 1,982 | 249 | 249 | 2,480 |
| clear | 1,344 | 168 | 169 | 1,681 |
| **undo** | **54** | **7** | **7** | **68** |

Other corpus observations:

- The planned complement words `by`, `to`, `of`, `oh` and Tier 2 word `a` have **zero clips** and are absent from the prepared dataset.
- The prepared dataset still contains the non-Tier-1 words `divided`, `the`, ten–ninety, hundred/thousand/million/billion, and `and`.
- `and` alone has 116,623 clips; `one` has 32,412; `two` has 23,097. By contrast, `minus` has 30 and `undo` has 68.
- The training notebook caps every class at 500, so it never uses the large majority of available Tier 1 training data. For the 17 words currently in the training notebook, the full train split has 86,907 clips; the notebook uses 7,086 (8.2%). For validation, the full 17-word validation split has 10,880 clips; it uses 5,263 (48.4%). The test split remains unused at 10,880 clips for those 17 words.

### 3.4 Major finding: speaker overlap across splits

`extraction_info.md` states:

> “The MSWC splits are separated by speaker, which avoids speaker leakage between train, validation and test.”

The prepared metadata contradicts that claim:

- There are **42,322** unique `speaker_id` values.
- **15,900 speakers (37.6%) appear in more than one split**; 3,465 appear in all three splits.
- **97,111 of 209,952 training clips (46.3%)**, **16,728 of 26,280 validation clips (63.7%)**, and **16,820 of 26,284 test clips (64.0%)** belong to speakers that also occur in another split.
- No `(speaker_id, keyword)` pair spans multiple splits (0 of 116,932 pairs), so the overlap is across different words. For example, one speaker can have `one`/`two` in test and `three`/`four`/`five`/`zero` in train.
- Reproducing the notebook's capped round-robin selection at the metadata level: **987 speakers overlap** between the capped training and validation sets, and **1,495 of 5,263 validation clips (28.4%)** come from speakers present in the capped training set.

This does not show direct same-word duplicates across splits, but it does mean the split is not speaker-disjoint in the way a speaker-independent speech evaluation normally requires. The model can potentially learn speaker/channel characteristics shared across different words. Reported validation metrics may therefore be optimistic for unseen speakers. The claims in `extraction_info.md` should be corrected or the dataset should be re-split by speaker and re-evaluated.

---

## 4. EDA Notebook (`spoken_calc.ipynb`)

The notebook has 15 cells and saved outputs. It is an exploratory analysis of the training split only.

### 4.1 Setup and loading (cells 1–4)

- Defines `DEFAULT_CSV_PATH = "data/metadata/dataset_info.csv"`, `DEFAULT_DATA_DIR = "data/dataset"`, `SAMPLE_RATE = 16000`.
- Defines `TIER1` with all 19 words, including `clear` and `undo`.
- Uses `load_clips(word, split="train", quantity=100, ...)` for each word.
- Saved output confirms shortages:
  - `minus`: 24 available
  - `divide`: 80 available
  - `undo`: 54 available
  - all other 16 words: 100 clips each
  - total loaded: 1,758 clips.

Because `load_clips` uses deterministic speaker round-robin selection, most 100-clip words contain 100 distinct speakers; `minus` has 24 clips/22 speakers, `divide` 80/76, and `undo` 54/53. This is a consequence of loading up to a cap across speakers rather than a random sample of clips.

### 4.2 Metadata summary (cells 5–6)

The notebook displays per-word counts, speaker counts, gender counts (male/female/other/unknown), and duration mean/min/max. Notable saved values:

- Almost all clips are exactly 1.0 s; the minimum duration is 0.968 s.
- Unknown-gender proportions vary strongly by word, e.g. `one` has 61 unknown-gender clips out of 100, `two` 45, `zero` 3.
- `clear` and `undo` are included in this EDA even though they are omitted from the current training notebook.

### 4.3 Signal statistics and plots (cells 7–12)

Saved outputs report:

- **14 clips are not 16,000 samples long**; their lengths range down to 15,488 samples (0.968 s). Affected words include `zero` (min 15,584), `one` (15,488), `five` (15,520), `six` (15,520), `point` (15,552), `power` (15,584), and `clear` (15,872).
- **15 clips have peak amplitude >= 0.99**, with peak amplitude reaching 1.0 for several words.
- RMS varies substantially: for example `eight` has minimum raw RMS 0.000522 and `one` 0.002128, while means are typically 0.03–0.08 and maxima around 0.12–0.33.
- Cells 10 and 12 draw 19×3 waveform and Hann-windowed DFT magnitude plots (0–8 kHz, -100 to 0 dB), saved as large base64 PNG outputs.
- Cell 14 provides an ipywidgets dropdown/button that plays random loaded clips and prints their metadata.

The EDA is useful for exposing the low-amplitude and length-variation issues, but it does not run preprocessing, feature extraction, modeling, or any test-split analysis.

---

## 5. Training Notebook (`spoken_calc_training.ipynb`)

The notebook has 20 cells and saved outputs from an executed run.

### 5.1 Configuration

Cell 1 currently sets:

```python
MAX_CLIPS_PER_WORD = 500
MFCC_TEMPORAL_BINS = 4
MODEL_TYPE = "cnn"  # "random_forest", "mlp", or "cnn"
MODEL_RANDOM_STATE = 42
CNN_EPOCHS = 15
CNN_BATCH_SIZE = 64
CNN_DEVICE = "cpu"
LOG_MEL_SETTINGS = {
    "n_mels": 40,
    "frame_length": 400,
    "hop_length": 160,
    "n_fft": 512,
}
```

The current `TIER1` list contains 17 words:

```text
zero, one, two, three, four, five, six, seven, eight, nine,
point, negative, plus, minus, times, divide, power
```

`clear` and `undo` are commented out on the same list line (`"power"#, "clear", "undo",`). The notebook validates `MODEL_TYPE` against the three supported options.

### 5.2 Loading and preprocessing (cells 3–9)

- `load_tier1_split(split)` loads up to 500 clips per word via `load_clips` with deterministic default selection.
- Saved training counts (7,086 total):
  - 500 clips for each of 13 words
  - `negative`: 359
  - `plus`: 123
  - `minus`: 24
  - `divide`: 80
- Saved validation counts (5,263 total): `zero` 219, `one` 500, `two` 500, `three` 500, `four` 500, `five` 500, `six` 482, `seven` 424, `eight` 339, `nine` 325, `point` 333, `negative` 45, `plus` 16, `minus` 3, `times` 317, `divide` 11, `power` 249.
- The notebook flags 37 training clips with raw RMS below 0.002, printing each keyword/path/RMS. It does not drop or filter them; those clips proceed through preprocessing, where unit-RMS normalization may amplify background noise.
- `preprocess_samples` applies `preprocess_clip` to every clip. Saved assertions confirm every prepared clip is exactly 16,000 samples.

### 5.3 Feature extraction (cells 10–11)

`feature_matrix(samples)` extracts:

- For `random_forest` or `mlp`: `mfcc_summary(..., temporal_bins=4)` → 130-dimensional vector per clip.
- For `cnn`: `log_mel_spectrogram(...)` → 40×101 array per clip.

Saved output for the configured CNN:

```text
Selected model: cnn
Feature matrices: (7086, 40, 101) (5263, 40, 101)
```

The notebook duplicates feature configuration locally (`LOG_MEL_SETTINGS`) rather than deriving it from `src`; it exports the settings alongside the model so inference stays in sync.

### 5.4 Models and validation results (cells 12–15)

Model configurations in the notebook:

- **Random Forest:** `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)`.
- **MLP:** `make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, early_stopping=True, random_state=42))` with balanced sample weights computed via `compute_sample_weight`.
- **CNN:** `SpectrogramCNNClassifier(epochs=15, batch_size=64, learning_rate=0.001, random_state=42, device="cpu")`.

The saved run was the CNN. Its validation results:

```text
Validation accuracy: 0.647
Validation macro-F1: 0.557
Majority-class accuracy: 0.042
Majority-class macro-F1: 0.005
Uniform-random accuracy baseline: 0.059
```

The printed "majority-class" baseline is technically misleading:

- The capped training set has 13 classes tied at 500 clips.
- `pd.Series(y_train).value_counts().idxmax()` resolves the tie to `zero`.
- Validation support for `zero` is 219/5,263 = 0.0416 ≈ 0.042.
- Several validation classes actually have 500 clips (`one`, `two`, `three`, `four`, `five`); predicting one of those would give 500/5,263 ≈ 0.095 accuracy. The reported baseline is therefore an all-`zero` baseline, not the validation majority-class baseline.

Per-class validation recall and support:

| Word | Support | Recall |
|---|---:|---:|
| zero | 219 | 0.785 |
| one | 500 | 0.794 |
| two | 500 | 0.630 |
| three | 500 | 0.720 |
| four | 500 | 0.662 |
| five | 500 | 0.546 |
| six | 482 | 0.892 |
| seven | 424 | 0.568 |
| eight | 339 | 0.788 |
| nine | 325 | 0.622 |
| point | 333 | **0.063** |
| negative | 45 | 0.822 |
| plus | 16 | 0.875 |
| minus | 3 | 0.667 |
| times | 317 | **0.445** |
| divide | 11 | 0.727 |
| power | 249 | 0.783 |

The full saved confusion matrix confirms systematic confusion rather than random errors:

- `point` is predicted as `five` (76), `one` (67), `nine` (54), `minus` (38), `three` (21), `divide` (17), `power` (10), `plus` (9), `four` (8), `eight` (5), etc. Only 21/333 are correct.
- `times` is predicted as `five` (70), `minus` (28), `plus` (15), `nine` (15), `three` (13), `six` (9), etc.; 141/317 correct.
- `five` is confused with `power` (53), `nine` (50), `four` (36), `one` (30), `divide` (18), `three` (11), `times` (8), `plus` (6), etc.
- `power` is confused with `four` (36), `five` (53), `seven` (12), `times` (10), `nine` (11), `one` (14), etc.
- The tiny classes also have tiny validation support: `minus` has only 3 validation clips, `divide` 11, `plus` 16. A single error moves their apparent recall substantially.

Cell 15 only prints that feature importances are available for Random Forest; it does not produce them for the CNN.

### 5.5 Artifact export and post-training helper (cells 16–19)

The notebook maps model types to stable paths:

```python
tier1_mfcc_random_forest.joblib
tier1_mlp.joblib
tier1_cnn.joblib
```

It saves a dictionary with:

- `model`, `model_type`, `labels` (`TIER1` in Tier 1 order)
- `feature_type` (`"log_mel"` for CNN, `"mfcc_summary"` otherwise)
- `mfcc` settings (n_mfcc=13, n_mels=40, frame_length=400, hop_length=160, n_fft=512, temporal_bins=4)
- `log_mel` settings

Saved output confirms `models/tier1_cnn.joblib`.

Verified content of the actual artifact on disk:

- Keys: `feature_type`, `labels`, `log_mel`, `mfcc`, `model`, `model_type`.
- `model_type = "cnn"`, `feature_type = "log_mel"`.
- `labels` in notebook Tier 1 order (17 words).
- `model` is `src.models.SpectrogramCNNClassifier`:
  - `epochs=15`, `batch_size=64`, `learning_rate=0.001`, `random_state=42`, `device="cpu"`.
  - `classes_` is alphabetically sorted by `np.unique` (`divide`, `eight`, `five`, ..., `zero`), which differs in order from `labels` but contains the same 17 words.
  - `n_features_in_ = (40, 101)`.
  - `state_dict_` contains six NumPy arrays; total 13,521 parameters:
    - Conv1: weight (16, 1, 3, 3), bias (16)
    - Conv2: weight (32, 16, 3, 3), bias (32)
    - Linear: weight (17, 512), bias (17)
- Size: 55,843 bytes.
- No training timestamp, dataset identifiers, split composition, seeds beyond hyperparameters, validation metrics, dependency versions, or artifact schema version are stored.

Cell 18 defines `calculate_from_segments(raw_segments)`, which preprocesses segments and calls the model with hand-written feature logic. It is not called with model predictions in the saved run; cell 19 only prints the parser result for `["seven", "minus", "three"] -> 4.0`. The markdown in cell 18 still calls continuous-utterance segmentation and microphone input "separate future steps", and notes that `clear`/`undo` need stateful behavior; both the segmentation and microphone features have since been implemented in `app.py`, while `clear`/`undo` remain unsupported in the calculator.

---

## 6. `src/` Module-by-Module Analysis

### 6.1 `src/dataset.py`

Responsibilities:

- Defines `Clip = namedtuple("Clip", ["signal", "keyword", "rel_path", "speaker_id", "gender", "duration_s", "split"])`.
- Caches metadata via `@lru_cache(maxsize=None)` keyed by `csv_path`.
- `load_clips(keyword, split="train", quantity=100, seed="non_random", *, csv_path, data_dir, sample_rate, valid_keywords)`:
  - Validates keyword membership, split, and seed.
  - Filters metadata by `keyword`, `split`, and `is_valid`.
  - Sorts candidates by `rel_path` with stable sort.
  - Warns to stdout when `quantity` exceeds available clips.
  - Groups clips by `speaker_id`, treating missing speaker IDs as `"unknown"`.
  - Selects round-robin across speakers (one clip per speaker per round) so clips are spread across speakers.
  - `seed="non_random"`: deterministic, no shuffling.
  - `seed="random"`: uses fresh system entropy to shuffle speaker order and clips within speakers.
  - integer seed: deterministic shuffle using `random.Random(seed)`.
  - Reads WAV with `scipy.io.wavfile.read`.
  - Uses `assert rate == sample_rate` and `assert data.ndim == 1`.
  - Converts `int16` by dividing by 32768.0; accepts floating WAV; rejects other dtypes.
  - Returns `Clip` objects with raw (un-preprocessed) signals.

Technical observations and risks:

- The lru_cache is unbounded and never invalidated. Editing or replacing the metadata CSV in a running process will not be reflected.
- `quantity <= 0` is not explicitly rejected; the loop simply returns no clips.
- `assert` validation disappears under Python optimization (`python -O`) and produces assertion-based errors rather than domain-specific exceptions.
- Errors from missing CSV columns surface as `KeyError`; the dashboard does not catch `KeyError`.
- `rel_path` is joined with `os.path.join(data_dir, row.rel_path)` and is relative to `data_dir` (`train/word/file.wav` or in tests `data/one.wav`). The dashboard defaults match this layout.
- The speaker round-robin is useful for reducing within-word speaker concentration, but it interacts with the dataset's split-level speaker overlap described above: different words can still share speakers across splits.

### 6.2 `src/preprocessing.py`

`preprocess_clip(signal, target_length, sample_rate=16000, eps=1e-8)`:

- Validates a non-empty 1D array (does not explicitly check finite samples; non-finite input propagates).
- Requires `sample_rate > 15000` Hz because of the 7500 Hz upper cutoff.
- Applies a zero-phase 4th-order Butterworth band-pass 80–7500 Hz via `scipy.signal.sosfiltfilt`.
- Removes the filtered signal's mean.
- Crops from the center if longer than `target_length`, or symmetrically zero-pads if shorter (left floor of half, remainder on right).
- Removes mean again, normalizes by `rms + eps`.
- Returns `float32`.

`preprocess_samples(samples, ...)` returns a new mapping of `Clip` tuples with signals replaced by preprocessed signals.

Key points:

- Both training and inference use the same `preprocess_clip` with `target_length=SAMPLE_RATE` (16,000 samples = one second at 16 kHz). This is a real consistency strength.
- Centering/cropping means a live segment longer than one second loses its outer portions; a short segment is zero-padded and then RMS-normalized, potentially boosting low-level noise.
- `sosfiltfilt` can fail for extremely short signals due to filter padding requirements, though segments are constrained by the segmentation minimum in normal app use.
- Silent input becomes zero after filtering and normalization; features remain finite by design.

### 6.3 `src/features.py`

Two feature families are implemented.

#### Log-Mel spectrogram

- `_hz_to_mel` / `_mel_to_hz` implement the standard 2595/700 mel scale.
- `_mel_filterbank` creates triangular filters spanning 0 to Nyquist with `n_mels + 2` points.
- `_log_mel_energies`:
  - Pads left by `frame_length // 2` (200) and right by `frame_length - left_pad` (200).
  - Frames with stride `hop_length` (160), giving 101 frames for a 16,000-sample signal (20 ms framing / 10 ms hop).
  - Applies a periodic Hann window via `scipy.signal.get_window("hann", frame_length, fftbins=True)`.
  - Computes FFT magnitude squared with `n_fft=512`.
  - Projects onto the Mel filterbank and takes `log(max(energy, eps))` with default `eps=1e-10`.
- `log_mel_spectrogram` returns the transpose `(n_mels, frames)` = `(40, 101)` for default settings, then **standardizes each spectrogram independently** by subtracting its overall mean and dividing by `max(std, eps)`. Standardization is not fit on the training set, but it is deterministic per clip and identical in training and inference.

#### MFCC summary

- Applies DCT type 2 orthonormal to the log-Mel energies and keeps the first `n_mfcc=13` coefficients.
- Global summary: 13 means + 13 standard deviations = 26 features.
- Optional temporal bins (`temporal_bins=4`): splits the 101 frames with `np.array_split` into 26/25/25/25 frames; for each block computes 13 means and 13 standard deviations, adding 104 features.
- With `temporal_bins=4`, total = 130 features.
- Validates dims, finiteness, positive settings, `n_mels >= n_mfcc`, and `temporal_bins` non-negative integer; rejects `temporal_bins` larger than the number of frames.
- No per-feature scaling is applied here; the MLP pipeline adds a `StandardScaler` trained on the training data, while Random Forest uses the raw summary features.

Technical notes:

- Feature ordering in the notebook's feature-name list matches the MFCC construction order: global means then global stds, followed by each temporal block's means then stds.
- Log-Mel standardization is per-clip (overall mean/std across all mels and frames), not per-frequency and not fitted globally; this is an intentional normalization choice but should be documented when comparing models.
- The notebook's `LOG_MEL_SETTINGS` omits `eps`, so training uses the default `1e-10`; the artifact's `log_mel` dict also omits `eps`, and `load_model_artifact` allows `eps` but defaults to the same value at inference.

### 6.4 `src/audio.py`

Functions:

- `chain_audio_segments(signals, sample_rate=16000, pause_ms=500)`:
  - Validates positive sample rate, non-negative integer `pause_ms`, at least one signal, each signal 1D, non-empty, finite.
  - Casts to float32 and concatenates with exact zero-valued silence of `round(sample_rate * pause_ms / 1000)` samples between clips.
  - Used by the upload UI to join multiple WAV files in upload order with a pause large enough to be detected by the segmenter.
- `decode_wav(audio_bytes, target_sample_rate=16000)`:
  - Reads WAV bytes through `scipy.io.wavfile.read`.
  - Rejects empty files, invalid sample rates, unsupported shapes/dtypes, non-finite values, and no usable audio.
  - Converts signed integer PCM by dividing by `max(abs(min_int), max_int)` (e.g. 32768 for int16); converts unsigned PCM around midpoint; casts floating PCM to float32.
  - Averages 2D multi-channel audio (axis 1) into mono.
  - Resamples to target rate using `resample_poly` with rational ratio from `gcd`.
  - Returns finite float32.
  - Supports WAV only, not compressed formats; this matches the app's upload filter (`type=["wav"]`) and microphone input, but callers cannot upload MP3/FLAC.
- `segment_audio(signal, sample_rate=16000, threshold_db=-35.0, min_silence_ms=300, min_segment_ms=120, padding_ms=60, frame_ms=20, hop_ms=10)`:
  - Validates mono, non-empty finite signal, positive sample rate, threshold in `[-100, 0)`, non-negative durations, positive frame/hop.
  - Computes short-time RMS over 20 ms frames / 10 ms hop with zero-padding at the end.
  - Uses an **adaptive threshold relative to the loudest frame**: `active = rms >= peak_rms * 10^(threshold_db/20)`. If peak RMS is at/below float epsilon, returns `[]`.
  - Converts active frame runs to sample ranges, merges runs whose gap is `<= int(min_silence_ms * sr / 1000 / hop_length)` frames.
  - Drops merged runs shorter than `min_segment_ms` before padding.
  - Adds `padding_ms` on both sides, clipped to signal bounds, and returns `AudioSegment(start_sample, end_sample, samples)` with copied samples.

Technical observations/risks:

- Because the threshold is relative to the loudest frame, a recording with one loud click can raise the threshold and suppress quieter words; conversely, a uniformly noisy recording can produce many false segments.
- Padding is applied after the minimum-duration check and independently to each segment; if two segments are separated by just over the minimum silence, their padded ranges can overlap because padding is not constrained against neighboring segment bounds.
- `min_segment_ms=0` still allows empty spans only if an active run exists; active runs always have at least one frame.
- The frame/hop defaults are not exposed in the dashboard; only threshold, min silence, min segment, and padding are user-adjustable.
- `decode_wav` errors such as invalid WAV structures can raise several SciPy/Python exception types; the app catches `OSError`, `ValueError`, and `EOFError`, not every possible parsing exception.

### 6.5 `src/models.py`

`SpectrogramCNNClassifier` is a picklable NumPy-state neural classifier that lazily imports PyTorch when used:

- Constructor defaults: `epochs=15`, `batch_size=64`, `learning_rate=0.001`, `random_state=42`, `device="cpu"`.
- Architecture:
  ```text
  Conv2d(1, 16, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)
  Conv2d(16, 32, kernel_size=3, padding=1) -> ReLU -> AdaptiveAvgPool2d((4, 4))
  Flatten -> Linear(32*4*4=512, class_count)
  ```
- Validates 3D `(samples, mels, frames)` finite features and one-dimensional matching labels.
- `fit`:
  - Encodes labels with `np.unique` (sorted alphabetical `classes_`), sets `torch.manual_seed(random_state)`, creates a CPU/selected-device network.
  - Uses a seeded DataLoader generator with shuffling and batch size.
  - Computes inverse-frequency class weights: `len(labels) / (len(classes) * class_counts)` and passes them to weighted `CrossEntropyLoss`.
  - Trains with Adam for the configured epochs; no validation set, no early stopping, no learning-rate schedule, no augmentation, no checkpointing. The last epoch's state is saved.
  - Stores weights as a dict of CPU NumPy arrays in `state_dict_`, plus `n_features_in_`.
- `predict_proba`:
  - Rebuilds the network from `classes_` and `state_dict_` for each call, loads NumPy weights as tensors, evaluates in batches, and returns softmax probabilities.
- `predict` wraps `predict_proba` and returns argmax class labels.

Risk notes:

- The model stores no optimizer/epoch/checkpoint selection state; inference only needs weights and hyperparameters, which is fine for portability, but rebuilding the network on every `predict_proba` call adds overhead and requires PyTorch at inference even though the serialized weights are NumPy arrays.
- Training uses class weights because the capped training set is imbalanced; validation still follows the capped natural distribution, where rare classes have very small support (3–16 clips), making per-class metrics noisy.
- No deterministic algorithm setting beyond standard seeds; reproducibility across PyTorch versions/devices is not guaranteed.

### 6.6 `src/inference.py`

Constants:

- `SAMPLE_RATE = 16000`
- `DEFAULT_MODEL_PATH = Path("models/tier1_mfcc_random_forest.joblib")` (legacy default path; that file is not currently present)

Functions:

1. `discover_model_artifacts(directory)`:
   - Sorted glob of `tier1_*.joblib` files only; directories excluded.
   - Currently finds `models/tier1_cnn.joblib`.

2. `load_model_artifact(path=DEFAULT_MODEL_PATH)`:
   - Raises actionable `FileNotFoundError` if missing.
   - Loads with `joblib.load` (trusted pickle).
   - Requires a mapping containing `model`, `labels`, `mfcc`.
   - Requires model to have callable `predict` and `predict_proba`.
   - Requires non-empty, unique labels; requires `mfcc` to be a mapping and rejects unknown keys; allowed keys are `n_mfcc`, `n_mels`, `frame_length`, `hop_length`, `n_fft`, `temporal_bins`.
   - `feature_type` defaults to `"mfcc_summary"` for legacy MFCC artifacts; accepts `"mfcc_summary"` or `"log_mel"`.
   - For `log_mel`, requires a mapping with allowed keys `n_mels`, `frame_length`, `hop_length`, `n_fft`, `eps`.
   - Note: validation is structural, not semantic. It does not require every allowed setting key to be present, does not verify that `artifact["labels"]` matches `model.classes_`, does not validate `model_type`, and does not verify feature dimensions against the model until prediction fails.

3. `_features_for_signal(signal, artifact)`:
   - Always calls `preprocess_clip(signal, target_length=16000, sample_rate=16000)`.
   - Dispatches to `mfcc_summary(..., **artifact["mfcc"])` or `log_mel_spectrogram(..., **artifact["log_mel"])`.
   - Returns `(processed_signal, features)`.

4. `predict_segments(segments, artifact)`:
   - Converts segments to list; rejects empty.
   - Accepts `AudioSegment` instances or raw signal arrays.
   - Preprocesses/features each segment sequentially, collects processed signals and feature arrays.
   - Stacks features and calls `model.predict_proba`.
   - Validates probability shape `(n_segments, n_classes)`.
   - Uses `model.classes_` for class mapping (not `artifact["labels"]`), takes argmax and corresponding probability as confidence.
   - Returns list of dicts: `word`, `confidence`, `samples`, `processed`, `features`, plus `start_sample`/`end_sample` for `AudioSegment` inputs.
   - Confidence is simply the top softmax probability; there is no rejection threshold or unknown/out-of-vocabulary handling.

5. `evaluate_labeled_split(artifact, *, csv_path, data_dir, split="validation", clips_per_class=100)`:
   - Allows only `validation` or `test` splits; requires positive `clips_per_class`.
   - Iterates over `artifact["labels"]` only (currently 17 Tier 1 words).
   - Calls `load_clips` per label with the cap, using the same deterministic speaker round-robin loader.
   - Performs the same preprocessing/feature extraction as inference.
   - Uses `model.predict` for predictions (not `predict_proba`).
   - Returns `labels`, `accuracy`, `macro_f1` (macro, zero-division 0), `per_class_recall`, `confusion_matrix`, `sample_counts`, and `total_samples`.
   - It reports recall, not per-class precision/F1, balanced accuracy, top-k, or calibration.
   - The default/UI cap of 100 clips per class changes evaluation class balance compared with the full split; rare classes still have fewer than the cap, while common classes are truncated.
   - Because selection is deterministic speaker round-robin per label, evaluation samples are not random draws from each split's full distribution.

Consistency strengths:

- Training, inference, and labeled evaluation all call the same `preprocess_clip` and feature functions with stored artifact settings.
- Legacy MFCC artifacts remain loadable through the `feature_type` default and the structural checks.
- The app discovers whichever model artifacts exist rather than hardcoding one model.

### 6.7 `src/calculator.py`

`evaluate_tokens(tokens)` normalizes a string by whitespace splitting or accepts an iterable, lowercases/strips each token, rejects empty tokens, and runs a recursive-descent parser over spoken Tier 1 tokens.

Supported digits: `zero`–`nine`.  
Supported operators: `plus`, `minus`, `times`, `divide`, `power`, plus unary `negative` and decimal token `point`.

Grammar and behavior:

```text
expression := term (("plus" | "minus") term)*
term       := unary (("times" | "divide") unary)*
unary      := "negative" unary | power
power      := number ("power" unary)?
number     := (digit | "point")+ with validation
```

- Addition/subtraction are left-associative.
- Multiplication/division are left-associative and bind tighter than addition/subtraction.
- Power is right-associative via `power := number ("power" unary)?`, and binds tighter than unary negation at the base in the implemented grammar: `negative one power two` evaluates as `-(1^2) = -1`, while `two power negative two` evaluates as `2^(-2) = 0.25`.
- Consecutive digit words concatenate into one number: `one two` → `12`, `one two divide four` → `3`.
- Leading decimal point is allowed: `point five` → `0.5`. Trailing decimal point is rejected: `one point` raises `ValueError`. Multiple points are rejected.
- Unary negation can be repeated; `negative negative one` evaluates to `1`.
- Division by zero raises `ValueError("Cannot divide by zero")`.
- Overflow during power raises `ValueError("Expression result is outside the supported range")`.
- `_finite_real` rejects complex and non-finite results.
- Unknown tokens fail with errors such as `Expected a number, got ...` or `Unexpected token ...`.

Known parser/calculator bugs and gaps:

1. **Uncaught `ZeroDivisionError` for zero to a negative power:** `evaluate_tokens(["zero", "power", "negative", "one"])` raises `ZeroDivisionError` rather than `ValueError`, because `_parse_power` only catches `OverflowError`. The app catches only `ValueError` around `evaluate_tokens`, so this can propagate as an unhandled error.
2. **`clear` and `undo` are absent from parser semantics.** They are listed as Tier 1 in the data/EDA/README word list, but `evaluate_tokens(["clear"])` fails as an operand and `format_expression(["clear"])` simply prints `"clear"` via the unknown-token fallback. No stateful calculator behavior exists for them.
3. **`format_expression` is display-only and does not validate input.** Examples:
   - `format_expression(["negative", "negative", "one"])` → `"− −1"`
   - `format_expression(["one", "point"])` → `"1."` even though evaluation rejects it
   - unknown/unsupported tokens (including `clear`, `undo`, arbitrary tokens) are emitted verbatim
   - `format_expression` does not add parentheses to disambiguate nested unary/power expressions; it is suitable for simple readable output but is not a canonical serialization.
4. **No parentheses or function vocabulary**, no exponent notation other than `power`, and no multi-word numbers beyond concatenated digit words (Tier 2 number words are not parsed).

### 6.8 `src/__init__.py`

Exports `Clip`, `evaluate_tokens`, `load_clips`, `log_mel_spectrogram`, `mfcc_summary`, `preprocess_clip`, and `preprocess_samples`. Audio, inference, models, and calculator formatting remain imported explicitly from their modules. This is clean and avoids importing PyTorch eagerly because `models.py` does not import torch at module load.

---

## 7. Streamlit Dashboard (`app.py`)

### 7.1 Initialization and model selection

- Sets page config `"Spoken Calculator Lab"` with wide layout.
- `ROOT` is the directory containing `app.py`.
- Discovers artifacts in `ROOT / "models"` sorted by path. If none exist, shows an error instructing the user to run the notebook export cell and stops.
- Sidebar selectbox lists available artifacts, with friendly labels for:
  - `tier1_mfcc_random_forest` → Random Forest (MFCC)
  - `tier1_mlp` → MLP (MFCC)
  - `tier1_cnn` → CNN (log-Mel)
- Changing the selected model clears session keys `live_analysis`, `evaluation`, and `evaluation_split`.
- Loads artifact via `load_model_artifact`; catches `FileNotFoundError`, `OSError`, and `ValueError` and stops on error.
- Sidebar radio switches between **Live testing** and **Labeled evaluation**.
- The artifact is loaded on every Streamlit rerun (no `st.cache_resource`), as is common in small Streamlit apps but potentially unnecessary file/pickle overhead on interactions.

### 7.2 Plotting helpers

- `_plot_waveform`: downsamples to at most ~50,000 points with step `max(1, len(signal)//50000)`, plots amplitude vs time, and optionally shades detected segments with translucent spans. Uses 16 kHz sample-rate assumptions at call sites.
- `_plot_spectrum`: multiplies signal by a Hann window of its length, computes `rfft`, converts magnitude to dB (`20*log10(max(magnitude, eps))`), plots frequency 0 to min(8 kHz, Nyquist). Does not normalize by signal length/energy or show phase.

### 7.3 Live testing view

Controls:

- Audio source radio: `WAV upload` or `Microphone`.
- WAV upload accepts multiple files (`.wav`), displays chain order, decodes each with `decode_wav`, chains them with `chain_audio_segments` at 16 kHz using `pause_ms = max(500, min_silence_ms + 100)`, displays captions and previews the combined audio.
- Microphone uses `st.audio_input("Record a spoken expression", sample_rate=16000)`.
- Segmentation settings expander with defaults:
  - Voice threshold relative to loudest frame: slider -60 to -10 dB, default **-35**
  - Minimum pause between words: 50 to 800 ms, default **300 ms**, step 10
  - Minimum word duration: 50 to 500 ms, default **120 ms**, step 10
  - Padding around words: 0 to 250 ms, default **60 ms**, step 10

On **Analyze recording**:

1. Starts a `time.perf_counter()` timer.
2. Takes `chained_signal` for uploads (decoding/chaining occurred before the button callback/timer on the script rerun) or decodes the microphone bytes inside the timer.
3. Calls `segment_audio` with current slider values.
4. If no segments, clears `live_analysis` and shows an error.
5. Calls `predict_segments(segments, artifact)`.
6. Evaluates recognized words with `evaluate_tokens`, catching only `ValueError` and storing either result or error string.
7. Stores `signal`, `segments`, `predictions`, `calculation`, and `elapsed_ms` (elapsed from timer start through prediction/calculation, excluding rendering and, for uploads, excluding prior decode/chaining) in `st.session_state["live_analysis"]`.
8. Catches `(OSError, ValueError, EOFError)` around the analysis path and shows an error.

Results display:

- Metrics: number of detected words, result (`:g` formatted or `Unavailable`), pipeline latency in ms.
- Expression as space-joined predicted words and formatted mathematical expression via `format_expression`.
- Warning if `evaluate_tokens` failed.
- Full recording playback, input waveform with detected segment shading.
- Per word:
  - Heading with word and top-class confidence percentage.
  - Playback of raw detected segment (`samples`).
  - Expander with progress bar for confidence, raw segment waveform, processed (filtered/normalized) waveform, and processed signal spectrum.

Technical/UX observations:

- The UI is rich and functional but all processing is batch after the full recording stops; there is no streaming recognition.
- **Session staleness:** `live_analysis` persists across reruns until the next analysis, an error, or a model change. Changing sliders, source, or uploaded files without clicking Analyze continues to display the previous recording/predictions.
- **Upload latency measurement is incomplete:** WAV decoding/chaining happens outside the timer. Microphone decoding is inside it.
- The app trusts the artifact's 16 kHz assumption and passes `sample_rate=16000` to playback/plots after `decode_wav` resampling, which is consistent.
- `predict_segments` forces every detected segment into one of the artifact's 17 labels; there is no unknown/rejection path, confidence threshold, or manual correction. A silent/noise segment can still receive a confident-looking class probability.
- The calculator exception catch misses `ZeroDivisionError` from `zero power negative one` and any unexpected parser errors.
- `st.audio` for raw segments uses the segment's own samples, which may be shorter/longer than 1 second; playback is fine, but feature extraction later center-crops/pads those segments internally.

### 7.4 Labeled evaluation view

Controls/defaults:

- Metadata CSV path defaults to `ROOT/data/metadata/dataset_info.csv`.
- Audio dataset directory defaults to `ROOT/data/dataset`.
- Split selectbox: `validation` then `test` (validation default).
- Maximum clips per class slider: 5 to 500, step 5, default 100.
- If test is selected, requires checkbox confirmation before enabling evaluation.
- Button calls `evaluate_labeled_split(...)`, stores metrics and split in session state.
- Catches `(AssertionError, OSError, ValueError)` around evaluation.

Displayed results:

- Accuracy, macro-F1, evaluated clip count.
- Per-word recall/support DataFrame.
- Confusion matrix heatmap with labels, axes, colorbar.

Observations:

- The split-safety guard for test is UI-only; the underlying function allows test whenever called.
- Evaluation is capped per class and uses deterministic round-robin speaker selection, not full-split random evaluation.
- No per-class precision/F1, no balanced accuracy, no confidence distribution, no test report export, no cache of extracted features, and no progress UI during potentially long feature extraction.
- Stored evaluation results are keyed only by session; changing split, CSV path, data directory, cap, or clicking around can leave old metrics visible labeled with the old `evaluation_split` until a new evaluation succeeds or fails.
- Uncaught exceptions such as missing CSV columns (`KeyError`) can surface outside the handled error set.
- Because model labels exclude `clear` and `undo`, those dataset words are never evaluated even though they are present in the Tier 1 dataset.

---

## 8. Tests

Run command:

```bash
python -m unittest discover -s tests -v
```

Observed result: **28 tests passed in 1.76 s**, including the PyTorch CNN test because `torch` is installed. No skips were reported.

Test inventory:

| File | Count | What is covered |
|---|---:|---|
| `tests/test_audio.py` | 6 | Chaining with detectable pause, invalid chaining, stereo decode + resample to 16 kHz, empty/invalid WAV rejection, segmentation merging/splitting behavior, silence yields no segments |
| `tests/test_calculator.py` | 8 | Formatting negative decimal expression, contiguous digit concatenation, precedence, negative decimal evaluation, right-associative power, string/leading-decimal input, incomplete expression rejection, division-by-zero rejection |
| `tests/test_features.py` | 6 | 26-feature MFCC shape/dtype/finiteness, silence finite features, temporal-bin ordering sensitivity, negative temporal_bins rejection, mono rejection, log-Mel shape `(40, 101)` |
| `tests/test_inference.py` | 7 | Artifact discovery sorting/filtering, missing model error, loading artifact, prediction with confidence/processed/features/start sample, log-Mel prediction, legacy global-MFCC compatibility, labeled validation evaluation |
| `tests/test_models.py` | 1 | CNN fit/predict_proba/predict and round-trip artifact through `joblib` and `predict_segments` (skipped only if PyTorch absent) |

Coverage gaps:

- No tests for `src/preprocessing.py` (filtering, centering/padding, RMS normalization, silence behavior, short signals).
- No tests for `src/dataset.py` (speaker round-robin, seeds, metadata filtering, warnings, dtype handling, missing metadata columns, caching).
- No tests for `app.py` or Streamlit session behavior.
- No tests for the notebooks or their duplicated helper logic.
- No end-to-end test from synthetic spoken-expression WAV chain → `decode_wav` → `segment_audio` → `predict_segments` → `evaluate_tokens` → displayed result.
- No parser tests for `zero power negative one`, complex results, overflow, `clear`/`undo`, repeated negative formatting, trailing point formatting, or malformed token types.
- No tests for artifact validation edge cases: mismatched labels vs `classes_`, missing required feature keys, unsupported `model_type`, corrupt pickle, feature dimension mismatch, or legacy artifacts with partial settings.
- No test asserting speaker disjointness or split integrity; the speaker overlap would not be caught by current tests.
- No test for UI stale state, test-confirmation behavior, or error handling beyond `ValueError`.

---

## 9. Cross-Cutting Consistency and Discrepancies

| Area | Documentation/intent | Actual implementation |
|---|---|---|
| **README structure** | Early-stage tree lists only `src/dataset.py` and `src/preprocessing.py` under `src/` in the “data gathering phase” section | Actual `src/` has eight modules (audio, calculator, dataset, features, inference, models, preprocessing, `__init__`) and the README's dashboard sections describe them indirectly |
| **README word list** | Lists all 44 extracted words, including `clear` and `undo`, across all tiers | EDA loads 19 Tier 1 words including `clear`/`undo`; training notebook uses 17 Tier 1 words with `clear`/`undo` commented out; artifact and labeled evaluation have 17 labels |
| **Speaker separation** | `extraction_info.md` says splits are speaker-separated and avoid speaker leakage | Metadata shows many speakers across splits; 28.4% of capped validation clips share a speaker with capped training clips, across different words |
| **Notebook final markdown** | Says continuous segmentation and microphone input are separate future steps; `clear`/`undo` need stateful behavior | `app.py` implements silence segmentation, chaining, uploads, and microphone input; `clear`/`undo` are still unimplemented in the parser and absent from the model |
| **Model artifacts** | README describes three possible artifacts: RF, MLP, CNN | Only `models/tier1_cnn.joblib` exists; `inference.DEFAULT_MODEL_PATH` still points to a nonexistent RF artifact (app uses discovery instead) |
| **Feature settings** | Feature settings are supposed to be exported so inference matches training | Artifact does include `mfcc` and `log_mel` settings and `feature_type`; however `log_mel` omits `eps` (defaults align at 1e-10), and `load_model_artifact` does not validate every required key or label/class alignment |
| **Validation baselines** | Notebook prints “Majority-class accuracy” | Tie-breaking in capped training selection makes the printed baseline all-`zero` (0.042), not the actual validation majority class (~0.095); wording is misleading |
| **Test split handling** | README and notebook say keep test for final evaluation | Test split is untouched by notebook; dashboard has a confirmation checkbox for test; no test metrics are saved in the repository |
| **Evaluation method** | Dashboard presents live segmentation and labeled evaluation side by side | Labeled evaluation uses isolated dataset clips and fixed per-class cap, not the live segmentation pipeline or full split distribution |
| **Tier 1 vocabulary** | `TIER1` naming appears in dataset, EDA, training, inference, dashboard | Training's `TIER1` is explicitly 17 words, while EDA's is 19 and dataset's Tier 1 has 19; no shared canonical constant exists, so drift is easy |
| **Data validity** | Extraction info says `is_valid` retained and invalid clips filtered by default | Prepared CSV has all 262,516 rows `is_valid=True`; metadata loader still filters on it, which is harmless but means invalid rows are unavailable unless re-extracted |

---

## 10. Limitations and Technical Risks

### High priority

1. **Speaker overlap/leakage characterization is wrong or the dataset is not speaker-disjoint.** Metrics may not reflect performance on unseen speakers, and the project's documentation currently makes a false assurance. Re-splitting by speaker and re-running the pipeline would give the cleanest answer.
2. **Missing end-to-end evaluation.** Live segmentation quality (false splits, merged words, padding/cropping, thresholds, chaining pauses) is never measured against ground-truth utterances. The reported 0.647 accuracy is isolated-word, oracle-segmented, capped validation accuracy.
3. **Test split has no recorded result.** The final held-out evaluation has not been run/saved in the notebook or repository, so the only quantitative result is validation, which was also used for model selection and notebook experimentation.
4. **Calculator uncaught exception.** `zero power negative one` raises `ZeroDivisionError` outside the app's `ValueError` handling. Any recognized sequence that leads to it can crash the live view.
5. **`clear` and `undo` are structurally inconsistent.** They exist in the dataset and some UI/EDA docs, are excluded from training, cannot be recognized by the current model, and have no calculator behavior. Either remove them consistently from Tier 1 documentation or implement stateful handling and retrain with them included.

### Model/quality risks

6. **Severe class imbalance and tiny rare-class validation support.** `minus` has 24 train / 3 validation clips, `divide` 80/11, `plus` 123/16, `negative` 359/45. Class-weighted loss helps training, but per-class metrics for rare classes are statistically fragile and the capped validation set retains non-uniform support.
7. **Weak `point` and operator recognition.** `point` recall is 0.063 and `times` 0.445; confusion matrix shows heavy cross-confusion among digits, `point`, `five`, `minus`, `plus`, `power`, and `divide`. The current CNN is very small (13,521 parameters), trained for 15 epochs on capped data with no augmentation, scheduled learning rate, validation checkpointing, or feature/model comparison recorded beyond the current notebook output.
8. **No confidence threshold or unknown rejection.** Every detected segment is forced into one of 17 classes; there is no way to reject low-confidence/silence/noise predictions or report out-of-vocabulary input.
9. **Preprocessing can amplify noise.** The 37 low-RMS training clips are flagged but retained; unit-RMS normalization can boost background noise, especially for short/quiet segments. Segmentation threshold relative to peak is sensitive to clicks/outliers.
10. **No end-to-end calculator tests for multi-word segmentation or state.** The parser supports arithmetic over recognized words only; it does not support Tier 2 number words, parentheses, `clear`, or `undo`.

### Reproducibility/operational risks

11. **Artifact is gitignored and lacks provenance.** A fresh checkout has no `models/` artifact and cannot start the dashboard without rerunning training; the artifact contains no training data hash, split description, versions, or metrics, so its exact relationship to the notebook output is not cryptographically verifiable.
12. **Dependency reproducibility is loose.** Requirements use lower bounds only and omit `joblib` directly; execution used Python 3.14 and newer library versions than many environments will have.
13. **Potential unhandled errors in UI/data paths.** Missing metadata columns raise `KeyError`, corrupt artifact pickles and other unexpected errors are outside some catch blocks, and `ZeroDivisionError` escapes calculator handling.
14. **Session state can display stale results.** Live analysis and evaluation results persist across changes to inputs/sliders/paths until re-run; depending on user actions, old outputs can be mistaken for current ones.
15. **Metadata cache staleness.** `_read_metadata` caches by path indefinitely for the process lifetime; editing or replacing the CSV requires a process restart to see changes.
16. **Performance/re-render costs.** Every Streamlit interaction reruns the script and reloads the joblib artifact; evaluation extracts features sequentially for up to `clips_per_class × 17` clips and plots all confusion/recall UI on each rerun. This is manageable at current caps but not optimized.

### Documentation risks

17. **README, training notebook markdown, and extraction info have drifted from the code.** The current README still contains the early-stage directory description and omits several implemented modules in that section. The training notebook's final markdown is outdated relative to the dashboard. The extraction info overstates speaker separation.
18. **No single canonical Tier 1 vocabulary/settings source.** EDA, training, parser, dataset, and README maintain separate lists/settings; this caused `clear`/`undo` and label-order/config drift risk.

---

## 11. Recommended Next Steps (prioritized)

1. **Verify and resolve split integrity:** determine why `speaker_id` overlaps across splits; if the project needs speaker-independent evaluation, re-split by speaker, document the new split, retrain, and re-evaluate. At minimum, correct the leakage statement and report metrics with the caveat.
2. **Run and record final test evaluation** with an explicit, versioned report including accuracy, macro-F1, per-class precision/recall/F1, support, confusion matrix, cap settings, and sample selection policy. Avoid using test iteratively for model selection.
3. **Build an end-to-end utterance evaluation** with synthetic or recorded multi-word expressions to measure segmentation, chaining, per-word accuracy, expression accuracy, and latency—not only isolated-clip accuracy.
4. **Fix calculator robustness:** catch `ZeroDivisionError` in exponentiation and convert to `ValueError`; add tests for zero/negative/fractional powers, overflow, repeated negatives, malformed formatting, and unsupported words. Decide explicitly whether `clear`/`undo` are in scope; if yes, implement stateful semantics and include them in training, otherwise remove them from Tier 1 claims/EDA.
5. **Improve recognition for weak classes:** collect/augment `minus`, `divide`, `plus`, `point`, `times`, and `undo` data or use better features/architecture; consider validation-based early stopping/checkpointing, class-balanced sampling, and more systematic comparison of RF/MLP/CNN with consistent splits.
6. **Strengthen artifact validation and provenance:** store artifact schema version, labels/classes check, feature settings, dependency versions, training split/cap/seed metadata, and validation metrics; add `joblib` to requirements; consider caching artifact loading in Streamlit. Ensure `labels` and `model.classes_` alignment is explicitly validated.
7. **Harden the dashboard:** clear stale live/evaluation session state when inputs or selections change; catch broader CSV/audio/parser errors; add confidence rejection or explicit low-confidence warning; include evaluation progress/status and per-class precision/F1; make latency measurement include upload decode/chaining or label it clearly as model-only after chaining.
8. **Expand tests:** add tests for preprocessing, dataset selection/seeds/metadata errors, artifact schema errors, parser edge cases, and an end-to-end synthetic pipeline test; add a smoke test for app helper logic and session state if practical.
9. **Reconcile documentation:** update README directory/module description, vocabulary scope, artifact list, training notebook final markdown, and extraction info speaker-separation statement so they match implemented behavior.

---

## 12. Bottom Line

The repository is a coherent, runnable prototype with good modular separation, consistent preprocessing between training and inference, a functioning Streamlit lab, and a passing unit-test suite. Its main weaknesses are not runtime bugs in normal paths but **evaluation integrity and scope gaps**: the dataset's claimed speaker disjointness is false in the prepared metadata, validation metrics are capped/isolated-clip metrics with no test report or end-to-end segmentation evaluation, rare/operator classes are weak, and documentation/configuration drift has left `clear`/`undo`, vocabulary lists, and future-work descriptions inconsistent. Fixing the split/evaluation story and hardening the calculator and artifact/UI error paths would materially improve confidence in the project's results.
