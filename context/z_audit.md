# Spoken Calculator: Pipeline Audit

## 1. Summary

The project works end to end. A recording is cut into words, each word is cleaned and turned into a grid of numbers (features), a small convolutional neural network (CNN) assigns each word one of 17 labels, and the label sequence is evaluated as a calculator expression. The saved CNN reaches **84.9% accuracy and 0.730 macro-F1** on the validation split, against 29.8% for always guessing the most common word.

The audit found one bug that can crash the dashboard, several points where the evaluation is weaker than the notebook text suggests, and a few smaller issues. The most important ones are:

| # | Severity | Finding |
|---|---|---|
| 1 | High (bug) | `zero power negative one` raises `ZeroDivisionError`. The dashboard only catches `ValueError`, so the page shows a traceback instead of a message. |
| 2 | High (evaluation) | Validation is not fully independent of training. 809 of the 10,880 tier-1 validation clips come from source recordings that also appear in training, and 4,832 share a speaker with training. The notebook says the model is "never judged on audio it was trained on", which overstates the case. |
| 3 | Medium (evaluation) | Some validation classes are tiny: `minus` has 3 clips, `divide` 11, `plus` 16. Their recall and their share of macro-F1 are very noisy. The `minus` recall of 0.333 is one correct clip out of three. |
| 4 | Medium | The near-silent filter (RMS < 0.002) is applied to the original clips but not to the replacement clips drawn to fill their place, so a quiet replacement can enter training unchecked. |
| 5 | Medium | Centering crops to one second around the detected speech. A clip whose detected speech is longer than one second loses its start and end. This is rare for single words but not checked. |
| 6 | Low | The CNN input (`frame_frequency`) is raw dB values with no standardization. The `log_mel` features are standardized globally, so the two feature types are treated differently. Not tested. |
| 7 | Low | Several notebook and docstring descriptions say "energy" where the code computes mean magnitude in dB. |
| 8 | Low | `models/default_tier1_frame_frequency_cnn.joblib` is a byte-identical copy of `models/tier1_frame_frequency_cnn.joblib`. The notebook writes only the second name, so the copy is a manual step. |
| 9 | Info | The `tests/` folder contains no test files, and `pytest` is not installed in `.venv`. Nothing automated checks the pipeline. |
| 10 | Info | Model choice was made by repeatedly scoring on the validation split, so validation scores are slightly optimistic. The test split has not been used. |

Everything below explains the pipeline first (Sections 2 to 4), then gives the stage-by-stage audit and the findings (Sections 5 to 7).

---

## 2. The pipeline at a glance

```
WAV recording
  │
  ▼  src/audio.py: decode_wav → 16 kHz mono float
  │
  ▼  src/audio.py: segment_audio → one AudioSegment per spoken word
  │
  ▼  src/preprocessing.py: preprocess_clip
  │     band-pass 80–7500 Hz → remove DC → centre speech → 1 s → unit RMS
  │
  ▼  src/features.py: frame_frequency_features → 100 frames × 8 bands (dB)
  │     transposed to (8 bands × 100 frames)
  │
  ▼  src/models.py: SpectrogramCNNClassifier.predict_proba → 17 probabilities
  │
  ▼  src/inference.py: predict_segments → word = highest probability
  │
  ▼  src/calculator.py: evaluate_tokens → number, or a clear error
```

Training follows the same chain on the dataset, and then stops at the saved artifact:

```
data/dataset + data/extra (CSV metadata)
  ▼  load_clips (up to 5,000 clips per word; extra fills gaps)
  ▼  remove RMS < 0.002 clips, replace them with unused clips
  ▼  preprocess_samples (same as above)
  ▼  feature_matrix (same extractor as inference)
  ▼  model.fit → model.predict on validation
  ▼  joblib.dump({model, labels, feature_type, settings}) → models/
```

The key design choice is that **training and inference share the same preprocessing and feature functions**. The notebook saves the feature settings inside the artifact, and `load_model_artifact` reads them back, so the classifier sees the same kind of input in both places. This is the most important property in the pipeline, and it holds in the code (see Section 5).

---

## 3. The four stages explained

This section explains each stage in plain language, with the code it refers to. It is written so that the reasoning can be followed without the course notes.

### 3.1 Preprocessing: making every clip comparable

Raw recordings differ in loudness, background hiss, low-frequency hum, and where the word sits in the clip. Preprocessing removes these differences so that the model compares the *sound of the word*, not the recording conditions.

**Step 1: Band-pass filter (80–7,500 Hz).** Human speech is mostly energy between about 100 Hz and 8 kHz. Low frequencies (rumble, handling noise) and very high frequencies (hiss) carry little of the word's identity. A fourth-order Butterworth filter keeps the band between 80 and 7,500 Hz. `sosfiltfilt` runs the filter forwards and then backwards, so the result has no phase shift. Words do not move in time because of the filter.

**Step 2: Remove the DC offset.** A recording can sit slightly above or below zero. Subtracting the mean removes that constant. A constant offset would otherwise appear as energy at 0 Hz in every spectrum.

**Step 3: Centre the speech.** Each clip is cut into 25 ms frames every 10 ms, and the RMS (root mean square, a measure of loudness) of each frame is computed. The threshold is set between the quiet floor (10th percentile) and the loud peak (95th percentile): `threshold = floor + 0.1 × (peak − floor)`. Frames above the threshold count as speech. The speech region is extended by 120 ms on each side, and the middle of that region is placed in the middle of a fixed window. This puts words in similar positions across clips.

**Step 4: Fix the length to one second (16,000 samples).** If the window is longer than the clip, zeros are added on both sides. If it is shorter, the centre is kept. Every clip now has the same number of samples, which the feature extractors need.

**Step 5: Normalise to unit RMS.** The clip is divided by its own RMS. A quiet speaker and a loud speaker saying the same word then produce the same feature values. The `eps` term prevents division by zero for an empty clip.

Result: a 16,000-sample, zero-mean, unit-loudness signal that contains the word roughly in the middle.

### 3.2 Feature extraction: turning sound into numbers the model can learn from

A model does not learn from raw samples well, because the same word looks different in every sample depending on exactly when it starts. Features describe the *frequency content* of the word over time instead.

**What the Fourier transform does.** The discrete Fourier transform (DFT) takes a block of samples and reports how much energy the block contains at each frequency. The FFT is a fast way to compute it. Speech sounds differ mainly in their frequency pattern: an "s" is high-frequency noise, an "ah" has strong low-frequency peaks (formants), an "n" has a nasal low-frequency hum. The spectrum shows these patterns.

**Why a window is applied.** A block of samples has hard edges where it starts and stops. Those edges create false frequencies, which smear the spectrum. A Hann window tapers each block smoothly to zero at both ends, which reduces the smearing. This is the `hann` window in `features.py`.

**Short-time analysis.** Speech changes quickly, so one spectrum for a whole word hides the timing. The `frame_frequency_features` function takes a 25 ms (400-sample) window, moves it every 10 ms (160 samples), and computes a spectrum for each position. Over one second that gives 100 frames. Each spectrum is 512 points (zero-padded FFT), covering 0 to 8,000 Hz in steps of about 31 Hz.

**Grouping into bands.** A 257-point spectrum per frame is more detail than needed. The spectrum is averaged into 8 bands, each 1,000 Hz wide. The average is taken over *magnitude*, then converted to decibels: `20 × log10(magnitude)`. Decibels compress a very large range of values into a manageable one, and they match how loudness is perceived.

**Result of the chosen feature (`frame_frequency`).** An array of 100 frames × 8 bands. The CNN expects a 2-D image-like input, so the array is transposed to 8 bands × 100 frames. The shape the model sees is therefore `(1, 8, 100)`: one channel, 8 rows, 100 columns.

**Other feature types in the project.** The notebook and dashboard also support:

- **MFCC summary** (`mfcc_summary`): mel-scaled log energies, then a discrete cosine transform. The mel scale spaces frequencies the way the ear does, with more resolution at low frequencies. The first 13 coefficients describe the spectral shape compactly. They are summarised by their mean and standard deviation over the whole clip and over four time blocks, giving a fixed-length vector for Random Forest or MLP models.
- **Log-Mel** (`log_mel`): the full 40-band log-mel spectrogram over time, standardized to zero mean and unit spread. This is the other CNN input.
- **Time domain** (`time_domain`): active duration, peak, RMS, zero-crossing rate (how often the sign changes; high for noisy sounds such as "s"), and frame energy statistics.
- **Global frequency** (`global_frequency`): 8 band levels over the whole clip, spectral centroid and spread, the frequency below which 85% of the energy lies, and the energy share below 1 kHz, 1–4 kHz, and above 4 kHz.
- **Combined**: time-domain and global-frequency features together.

The default artifact uses `frame_frequency`, which keeps the time order of the word. That is why a CNN can use it.

### 3.3 Model training: how the CNN learns

The default model is `SpectrogramCNNClassifier` in `src/models.py`. It is a small network of about 13,500 parameters. Its layers, in order, are:

| Layer | Output shape | What it does |
|---|---|---|
| Input | 1 × 8 × 100 | One 8-band, 100-frame "picture" of the word |
| Conv 3×3, 1→16 channels, padding 1 | 16 × 8 × 100 | Learns 16 small local patterns (e.g. a rising band over three frames) |
| ReLU | same | Sets negative values to zero, so the layer can represent non-linear patterns |
| MaxPool 2×2 | 16 × 4 × 50 | Keeps the strongest response in each 2×2 patch, halving the size |
| Conv 3×3, 16→32 channels | 32 × 4 × 50 | Combines the first patterns into 32 more complex ones |
| ReLU | same | Non-linearity |
| Adaptive average pool to 4×4 | 32 × 4 × 4 | Averages the 50 time steps down to 4, giving a fixed size |
| Flatten | 512 | Turns the grid into a vector |
| Linear 512→17 | 17 | One score per word |

The 17 scores are turned into probabilities by softmax (exponentiating and normalising, so they are positive and sum to 1).

**How it learns.**

- **Loss function**: cross-entropy. It measures how much probability the model gives to the correct word. If the correct word gets probability 0.9, the loss is small; if it gets 0.01, the loss is large.
- **Class weights**: each word's weight is `total ÷ (17 × count)`. Rare words such as `minus` (216 clips) weigh more than common words such as `one` (5,000). Without this, the model could ignore rare words and still score well on accuracy.
- **Optimiser**: Adam with learning rate 0.001. Adam adjusts each weight's step size based on its recent gradients.
- **Batches**: 64 clips at a time, shuffled every epoch. With 48,924 training clips that is about 765 updates per epoch.
- **Epochs**: 15 passes over the training data, about 11,500 weight updates in total.
- **Seed**: 42, so the random initialisation and shuffling are repeatable.

**What the notebook does with the data before this.** Load, clean, and preprocess all happen once. The features are computed once and stored in memory as `X_train` (48,924 × 8 × 100 values) and `X_validation` (10,880 × 8 × 100). Each clip is therefore processed the same way every epoch.

**What is not done.** The training loop has no early stopping and no validation during training. The model is trained for exactly 15 epochs and then evaluated once. This is simple and acceptable for a course project, but it means the number of epochs was not tuned on held-out data.

### 3.4 Classification: from a recording to a number

This is the path the dashboard follows.

1. **Decode.** `decode_wav` reads the WAV (or microphone recording), converts integer samples to floats between −1 and 1, averages stereo to mono, and resamples to 16 kHz if needed.
2. **Segment.** `segment_audio` computes the RMS of 20 ms frames every 10 ms. A frame is "active" if its RMS is within the chosen threshold (default −35 dB) of the loudest frame. Runs of active frames are word candidates. Silences shorter than 300 ms are bridged, so a short dip inside a word does not split it. Candidates shorter than 120 ms are discarded as clicks. Each kept word gets 60 ms of padding.
3. **Preprocess and extract.** Each segment goes through exactly the same `preprocess_clip` and `frame_frequency_features` as the training clips.
4. **Predict.** The CNN returns 17 probabilities for each segment. The word is the highest one, and the displayed confidence is that probability.
5. **Calculate.** `evaluate_tokens` reads the word sequence with the calculator grammar: numbers are digit sequences with an optional `point`; `negative` applies to the number that follows; `times` and `divide` bind more tightly than `plus` and `minus`; `power` is right-associative (`two power three power two` = 2^(3^2) = 512). Division by zero and malformed sequences raise a `ValueError` that the dashboard displays.

**How to read the confidence.** Confidence is the softmax probability, so it measures how strongly the model prefers its choice. It is not a calibrated chance of being right. The class weights also shift the probabilities toward rare words. A low confidence, or a close second choice, usually means the word sounds like another one (the confusion matrix shows which pairs).

---

## 4. Data and labels

- Metadata: `data/metadata/dataset_info.csv`, 262,516 rows. Only `is_valid = True` rows are used.
- Tier-1 words used: 17 (zero–nine, plus, minus, times, divide, negative, power, point).
- Training split, tier-1 clips in the main dataset: 86,907 before cleaning. After the 5,000-per-word cap with the `data/extra` top-up, 48,924 remain.
- Validation split: 10,880 tier-1 clips, all from the main dataset.
- Test split: not loaded by the training notebook.
- Speaker gender in the training split (valid rows): MALE 95,264, FEMALE 24,144, unknown 87,517, OTHER 3,027. Male voices are about four times as common as female voices among the labelled clips.
- Augmentation: `data/extra/clip_generation_script.py` creates pitch-shifted and speed-changed copies of original clips. Of the 86,907 tier-1 training rows, 2,203 are augmented copies (for example `one` 1,433 and `two` 244). Only 3 augmented tier-1 clips are in validation.

---

## 5. Stage-by-stage audit

### 5.1 Loading (`src/dataset.py`, training notebook section 1)

- **What works**: clips are chosen deterministically (speaker-balanced round-robin when the seed is `non_random`), and the sample rate and mono shape are checked with assertions.
- **Check**: the notebook's loading output matches the metadata (for example `zero` has 1,747 training rows and the notebook loads 1,747).
- **Note**: the `data/extra` top-up is applied to training only, as the notebook text says. Validation never uses extra clips.

### 5.2 Cleaning (training notebook section 2)

- **What works**: the 314 raw clips with RMS below 0.002 are identified and removed. Their per-word counts sum to 314, as printed.
- **Issue (Medium, finding 4)**: `load_replacement_clips` draws replacements from unused training clips but does not apply the RMS threshold to them. A replacement can be just as quiet as the clip it replaces. The fix is one condition in `load_replacement_clips`, applied before the replacement is appended.
- **Note**: replacements are drawn from unused rows, which is correct. Some replacements may come from the same source recording as an existing clip. That is expected for this dataset.

### 5.3 Preprocessing (`src/preprocessing.py`)

- **What works**: the filter is zero-phase, the output length is checked, and the same function is used in training, notebook demo, and dashboard.
- **Issue (Medium, finding 5)**: the centring window is one second. If the detected speech is longer, `_center_active_speech` keeps only the middle second. For a single word this is rare, but a long or slurred word, or a clip with a noise burst that is detected as speech, can lose its edges. The notebook does not check how often this happens. A simple count of clips where `speech.size > target_length` would answer the question.
- **Issue (Low)**: the percentile threshold assumes the clip contains both silence and speech. A clip that is all speech, or all noise, gets a threshold that is not meaningful. It still produces a valid one-second output, so this is a quality concern rather than a crash.

### 5.4 Feature extraction (`src/features.py`)

- **What works**: inputs are validated (mono, finite, positive integers), the window is periodic and matches the stated Hann window, and the frame count is always 100 for one second at a 160-sample hop. The notebook confirms the training and validation shapes are `(8, 100)`.
- **Issue (Low, finding 6)**: `frame_frequency_features` returns dB values with no standardization. `log_mel_spectrogram` standardizes its output over the whole clip. The two CNN input types are therefore on different scales. The CNN still reaches 84.9%, so this is not a failure, but input standardization could help training speed and stability. This is untested.
- **Issue (Low, finding 7)**: the notebook markdown and the function descriptions say "energy". The code computes the mean magnitude per band and then takes `20 log10`, which is a decibel level of magnitude, not an energy. The numbers are correct for the code; the words are slightly off.
- **Note**: band edges use `frequencies >= lower and < upper`, with the top band inclusive. The bands are disjoint and cover 0 to 8,000 Hz.

### 5.5 Model (`src/models.py`)

- **What works**: class weights, a seeded shuffle, softmax output, and `predict_proba` that rebuilds the network from stored weights. `fit` checks the label count and feature dimensionality.
- **Note**: `predict_proba` rebuilds the network on every call. It is correct but does unnecessary work. This only matters for speed and is not a bug.
- **Note**: the saved state is stored as NumPy arrays, which keeps the artifact portable. Loading still requires the `src` package to be importable, because the pickle refers to `src.models`.

### 5.6 Inference and artifacts (`src/inference.py`, `app.py`)

- **What works**: `load_model_artifact` checks that the artifact has a model with `predict` and `predict_proba`, unique labels, a supported feature type, and valid settings for that feature type. `predict_segments` checks the probability matrix shape. The default artifact loads and reports `cnn`, `frame_frequency`, 17 labels, and an input shape of `(8, 100)`.
- **Consistency**: `_features_for_signal` uses the saved settings (`**artifact["frame_frequency"]`), not the defaults in code. Training and inference therefore cannot drift apart silently.
- **Issue (High, finding 1)**: in `src/calculator.py`, `_parse_power` catches `OverflowError` but not `ZeroDivisionError`. The input `zero power negative one` computes `0.0 ** -1`, which raises `ZeroDivisionError`. In `app.py` (lines 177–180), only `ValueError` is caught around `evaluate_tokens`, so the exception escapes and Streamlit shows a traceback. Verified by running the parser directly. The fix is to raise `ValueError` for a zero base with a negative exponent in `_parse_power`, or to add `ZeroDivisionError` to the caught exceptions in `app.py`.
- **Issue (Low, finding 8)**: the default artifact is a copy of the notebook's output, made by hand. Both files are byte-identical (verified with `cmp`). If the notebook is re-run, `default_tier1_frame_frequency_cnn.joblib` will not update.
- **Issue (Low)**: the result display uses `f"{calculation['result']:g}"`, which shows six significant digits. `1 ÷ 3` is displayed as `0.333333`. This is a presentation choice and is acceptable if known.

### 5.7 Dashboard (`app.py`)

- **What works**: the recording is segmented, each word is classified, and the expression is shown with the mathematical symbols. Segmentation settings are exposed as sliders, and waveforms and spectra are plotted for each word. The labeled-evaluation page reports accuracy, macro-F1, per-class recall, and a confusion matrix.
- **Issue (High, finding 1)**: see Section 5.6.
- **Note**: the evaluation page uses the default `dataset_info.csv` and `data/dataset` paths and the validation split by default. This is the right place for interactive checks, and the test split is behind a confirmation checkbox, which is good practice.

### 5.8 Evaluation

The numbers below come from the training notebook output (cell 6).

| Measure | Value | Baseline |
|---|---|---|
| Validation accuracy | 0.849 | majority class 0.298; uniform random 0.059 |
| Validation macro-F1 | 0.730 | majority class 0.027 |

Per-word recall (validation):

| Word | Recall | Validation clips |
|---|---|---|
| six | 0.963 | 482 |
| eight | 0.944 | 339 |
| negative | 0.933 | 45 |
| three | 0.918 | 1,199 |
| divide | 0.909 | **11** |
| zero | 0.900 | 219 |
| two | 0.893 | 2,311 |
| plus | 0.875 | **16** |
| power | 0.867 | 249 |
| seven | 0.858 | 424 |
| times | 0.858 | 317 |
| four | 0.846 | 719 |
| one | 0.808 | 3,243 |
| nine | 0.794 | 325 |
| point | 0.694 | 333 |
| five | 0.701 | 645 |
| minus | 0.333 | **3** |

**Reading these numbers.**

- Accuracy is dominated by common words. `one` has 3,243 validation clips and `minus` has 3.
- Macro-F1 gives each word the same weight, so `minus` (3 clips) counts as much as `one` (3,243). This is why macro-F1 is the right headline measure here, but it also means that the low-support words decide much of the score. Changing one or two `minus` clips would move the macro-F1 noticeably. The `minus` result should not be read as a measured weakness until more validation clips are available.
- `point`, `five`, and `nine` have the lowest well-supported recall. The confusion matrix (cell 7 of the notebook) shows which words they are confused with. Confusions between acoustically similar words are the expected failure.

### 5.9 Validation independence (finding 2)

I checked whether validation clips share material with training clips, using the metadata:

- 809 of the 10,880 tier-1 validation clips come from a source recording (`file` name, ignoring the `__augmentation` suffix) that also appears in the training split. The same recording can contain more than one word, so the word is different, but the audio is related.
- 4,832 of the 10,880 tier-1 validation clips have a speaker who also appears in training.
- Across the whole main dataset, 3,956 source files and 8,286 speakers are shared between training and validation.

Speaker overlap is common in random splits of crowd-sourced speech and is a known limitation: it means the scores estimate performance on *known* voices more than on new ones. The source-recording overlap is more concerning, because the same audio can appear in both sets. Neither overlap is a bug in the code; both are facts about how the splits were built. The notebook text ("the model is never judged on audio it was trained on") should be corrected to say that speakers and some source recordings are shared, or the splits should be rebuilt by speaker or by source file.

### 5.10 Tests and reproducibility (finding 9)

- `tests/` contains no test files, only `__pycache__`.
- `pytest` is not installed in `.venv`.
- The notebook sets seeds for the model (`random_state=42`, `torch.manual_seed`) but the replacement clips are drawn with `np.random.default_rng()` without a seed, and the notebook text acknowledges that counts change between runs. The validation scores will therefore vary a little between runs.

---

## 6. Ranked recommendations

1. **Fix the power bug** (finding 1). In `_parse_power`, raise `ValueError` when the base is zero and the exponent is negative. Add a test with `zero power negative one`.
2. **Apply the RMS filter to replacement clips** (finding 4). One condition in `load_replacement_clips`.
3. **Report the validation limits** (findings 2 and 3). Correct the notebook text, and add per-class support to the printed results. Consider a speaker-disjoint split, or at least report results with and without the overlapping sources.
4. **Count centring truncation** (finding 5). Add a count of clips where detected speech exceeds one second.
5. **Test input standardization for the frame-frequency CNN** (finding 6). Compare with and without a global mean/std normalisation.
6. **Correct the "energy" wording** (finding 7) and **add a short test folder** (finding 9) covering the calculator, the artifact loader, and the feature shapes.
7. **Make the default artifact a step in the notebook** (finding 8), so the copy is not manual.

---

## 7. Method and limits of this audit

- Read: `src/preprocessing.py`, `src/features.py`, `src/models.py`, `src/inference.py`, `src/audio.py`, `src/dataset.py`, `src/calculator.py`, `app.py`, and the training notebook's code and outputs.
- Ran: the calculator on edge cases; the default artifact loader (it loads and reports the expected shape); a metadata analysis of splits, speakers, augmentation, and source-file overlap; `cmp` on the two model files.
- Not run: the full training notebook, the dashboard in a browser, or any new training. The validation numbers are copied from the notebook output, not recomputed.
- The class materials in `context/` were not used as a source of facts in this audit. The signal-processing concepts in Section 3 (sampling, windowing, the DFT, filtering, and the mel scale) are standard and are explained directly.
