# Task: add the first EDA cells to `spoken_calc.ipynb`

## Context
The notebook already has the imports, constants (`SAMPLE_RATE`, `TIER1`) and the `load_clips(...)` function, which returns a list of `Clip` namedtuples with fields `(signal, keyword, rel_path, speaker_id, gender, duration_s, split)`.

Add the cells below **after the existing ones**, in this order. Do not modify the existing cells. Do **only** what is described here: no preprocessing, features, models or tests. Keep the notebook simple and straightforward: one short markdown heading per step, then the code cell. Use `numpy`, `pandas`, `matplotlib` and `IPython` / `ipywidgets` only.

## Step 1: load the data into a dictionary
Create this cell exactly:
```python
train_samples = {word: tuple(load_clips(word, split="train", quantity=100)) for word in TIER1}
```
This lets us look up `train_samples["zero"]` by word name. All later cells use only `train_samples`. Do not reload the audio again. Print the number of clips per word as a check (some words have fewer than 100 clips, for example `minus`).

## Step 2: per-word metadata summary
Build one `pandas` DataFrame with one row per word in `TIER1`, using the clips in `train_samples`, with these columns:
- `n_clips`
- `n_speakers`: number of distinct `speaker_id`
- `male`, `female` (and `other` or `unknown` if present): number of clips by gender
- `dur_mean`, `dur_min`, `dur_max`: statistics of `duration_s`

Display the DataFrame. Handle missing `speaker_id` and `gender` values without crashing.

## Step 3: per-signal statistics
For **every clip** compute:
- `length`: `len(signal)` in samples
- `peak`: maximum absolute amplitude
- `rms`: root mean square, `sqrt(mean(signal**2))`

Then show one DataFrame with one row per word, summarising these over the clips of that word: `len_min`, `len_max`, `peak_mean`, `peak_max`, `rms_mean`, `rms_min`, `rms_max`. Also print how many clips in total do not have exactly 16000 samples, and how many have `peak >= 0.99` (possible clipping).

## Step 4: waveform plots
For the words `["zero", "one", "eight", "plus", "point"]`, take the **first 3 clips** of each word from `train_samples` (these are from different speakers because of the loader's round-robin).

Make one figure with 5 rows (one per word) and 3 columns (one per clip):
- x axis: time in seconds (`n / SAMPLE_RATE`), y axis: amplitude.
- Each subplot title: the word and the `speaker_id` (shortened) or the clip number.
- Use the same y limits (-1 to 1) in all subplots, label the axes, and use `tight_layout`.

## Step 5: DFT magnitude plots
Same words, **same 3 clips** per word, same figure layout (5 rows x 3 columns).

For each clip:
1. Multiply the signal by a Hann window of the same length (`scipy.signal.get_window("hann", len(x))`).
2. `X = np.fft.rfft(x * w)` and `f = np.fft.rfftfreq(len(x), d=1/SAMPLE_RATE)`.
3. Magnitude in dB: `20 * np.log10(np.abs(X) / np.max(np.abs(X)) + 1e-12)`, so the largest peak is at 0 dB (as in Lecture 3).
4. Plot dB against frequency in Hz, with x range 0 to 8000 Hz and y range from -100 dB to 0 dB. Label the axes.

## Step 6: listening cell
Add an interactive cell with `ipywidgets`:
- A dropdown with all the words in `TIER1`.
- A button "Play random clip". When pressed, it picks a random clip of the selected word from `train_samples[word]` and displays `IPython.display.Audio(clip.signal, rate=SAMPLE_RATE)`.
- Also print the clip's `rel_path`, `speaker_id`, `gender` and `duration_s` below the player, so that a bad clip can be traced back to its file.

If `ipywidgets` is not installed, tell me instead of installing silently - dont do this tehn leave a spaceholder with a small comment

## Rules
- Keep every cell short and readable, with clear variable names and a one-line comment only where needed.
- No test code, no extra helper frameworks, no saved outputs that are not needed.
- When you finish, summarise briefly what you added and anything you assumed.




plan:
1. Load training clips
Markdown: ## 1. Load the training clips
train_samples = {word: tuple(load_clips(word, split="train", quantity=100)) for word in TIER1}
print({word: len(clips) for word, clips in train_samples.items()})
The required dict line stays exactly as given; the count print is the one extra line in the same cell. (Say if you want it as a separate cell instead.)
2. Per-word metadata summary
Markdown: ## 2. Metadata per word
rows = []
for word, clips in train_samples.items():
    genders = [str(c.gender).upper() for c in clips]
    rows.append({
        "word": word,
        "n_clips": len(clips),
        "n_speakers": len({c.speaker_id for c in clips if pd.notna(c.speaker_id)}),
        "male": genders.count("MALE"),
        "female": genders.count("FEMALE"),
        "other": genders.count("OTHER"),
        "unknown": sum(g not in ("MALE", "FEMALE", "OTHER") for g in genders),
        "dur_mean": np.mean([c.duration_s for c in clips]),
        "dur_min": np.min([c.duration_s for c in clips]),
        "dur_max": np.max([c.duration_s for c in clips]),
    })
pd.DataFrame(rows).set_index("word")
Assumption: word becomes the index; "NAN"/missing gender falls into unknown, missing speaker_id is skipped in n_speakers.
3. Per-signal statistics
Markdown: ## 3. Signal statistics
clip_stats = pd.DataFrame([
    {"word": c.keyword, "length": len(c.signal), "peak": np.abs(c.signal).max(),
     "rms": np.sqrt(np.mean(c.signal ** 2))}
    for clips in train_samples.values() for c in clips
])

summary = clip_stats.groupby("word").agg(
    len_min=("length", "min"), len_max=("length", "max"),
    peak_mean=("peak", "mean"), peak_max=("peak", "max"),
    rms_mean=("rms", "mean"), rms_min=("rms", "min"), rms_max=("rms", "max"),
).reindex(TIER1)
summary
print("Clips not 16000 samples:", (clip_stats["length"] != SAMPLE_RATE).sum())
print("Clips with peak >= 0.99:", (clip_stats["peak"] >= 0.99).sum())
4. Waveforms
Markdown: ## 4. Waveforms
import matplotlib.pyplot as plt

words = ["zero", "one", "eight", "plus", "point"]
fig, axes = plt.subplots(5, 3, figsize=(12, 10))
for row, word in enumerate(words):
    for col, clip in enumerate(train_samples[word][:3]):
        ax = axes[row, col]
        ax.plot(np.arange(len(clip.signal)) / SAMPLE_RATE, clip.signal, linewidth=0.8)
        speaker = "unknown" if pd.isna(clip.speaker_id) else str(clip.speaker_id)[:8]
        ax.set_title(f"{word} — {speaker}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_ylim(-1, 1)
fig.tight_layout()
The first 3 clips per word are indeed from 3 different speakers thanks to round-robin.
5. DFT magnitudes
Markdown: ## 5. DFT magnitude spectra
from scipy.signal import get_window

fig, axes = plt.subplots(5, 3, figsize=(12, 10))
for row, word in enumerate(words):
    for col, clip in enumerate(train_samples[word][:3]):
        ax = axes[row, col]
        x = clip.signal
        X = np.fft.rfft(x * get_window("hann", len(x)))
        f = np.fft.rfftfreq(len(x), d=1 / SAMPLE_RATE)
        mag_db = 20 * np.log10(np.abs(X) / np.max(np.abs(X)) + 1e-12)
        ax.plot(f, mag_db, linewidth=0.8)
        ax.set_title(f"{word} — {col + 1}")
        ax.set_xlim(0, 8000)
        ax.set_ylim(-100, 0)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
fig.tight_layout()