# Spoken Calculator – Project Development Guide

Word recognition with signal processing · MECD01 mini-project · built from your spec, your extraction report and Lectures 1–3

## 1. Where you are and where you're going

**Done:** data gathering. You have 16 kHz, mono, 16-bit WAV clips, split by speaker into `train` / `validation` / `test`, plus `dataset_info.csv` with word, speaker, gender, tier and duration.

**Left to do (in this order):**

1. Setup and exploratory data analysis (EDA)
2. Preprocessing
3. Feature extraction (time domain and frequency domain)
4. Baseline classifier
5. Experiments that answer the research questions
6. Error analysis
7. Segmentation and the calculator application
8. Report, notebook and presentation

The grading reminder from Lecture 1: the project is half of your component, capped at exam + 5. It is split 40% technical quality, 40% report and 20% presentation. The deliverables are the report, the code and an in-person presentation, supported by **one well-structured notebook under Git**. The report is worth as much as the code, so write it as you go instead of leaving it to the end.

The mini-project template from the lecture is: load and preprocess, EDA, time and frequency features, fit a classifier, interpret and iterate. Your plan follows this exactly.

## 2. Rules of the game (read this once, then keep it in mind)

- **Stay inside the course.** Everything signal-processing related should be justified with Lectures 1–3: sampling and aliasing, LTI systems and FIR filters, the Z transform and frequency response, the DFT, bin spacing, leakage and windows, dB, and Butterworth filters. Anything beyond that (for example MFCCs or neural networks) is out of scope. The classifier is meant to be simple (random forest, as in your spec).
- **Never touch the test set until the very end.** All design choices (window, length, filter, features, hyperparameters) are decided on `validation`. The test set is used once, for the final numbers.
- **Change one thing at a time.** Your research questions are ablations. Fix a baseline pipeline, then vary a single choice and measure the effect.
- **Fix the random seed** and write down every parameter. Results must be reproducible from the notebook.
- **Report error rate (and more).** Your spec says error rate. Also keep per-class recall, macro-averaged F1 and the confusion matrix, because the classes are very unbalanced (see section 3).

## 3. Phase 1 – Setup and EDA

### 3.1 Setup

- Create one notebook (plus a small `src/` or helper module if the notebook gets long) in the Git repo you already have. Commit early and often.
- Write a loader that returns `(signal, label, split, speaker)` from `dataset_info.csv` and the WAV files. Use the metadata instead of walking folders.
- Keep `data/dataset` in `.gitignore` (the README already says it's too big for the repo).

### 3.2 What your extraction report already tells you

These facts will shape every decision, so read them carefully:

| Issue | Evidence | Consequence |
| --- | --- | --- |
| **Severe class imbalance** | `one` has 32,412 clips; `minus` has 30, `undo` 68, `divide` 102, `plus` 155, `negative` 449 | A classifier that predicts `one` all the time would look "accurate". You need balancing and per-class metrics. |
| **Tiny test sets for rare words** | `minus` has 3 test clips, `undo` 7, `divide` 11, `plus` 16 | Their test error rates are extremely noisy. Say so in the report, and consider recording your own clips for these words. |
| **Missing words** | `by`, `to`, `of`, `oh` and `a` have 0 clips | Drop them from the vocabulary. They were only optional complements anyway. |
| **`and` and `the` are huge** | 116,623 and 17,657 clips | They are not in Tier 1. Use them only if you want a "reject / non-command" class, and subsample heavily. |
| **Clips are not trimmed or padded** | Extraction notes say length normalisation is left to you | Your preprocessing has to handle length. This is also part of research question 1. |
| **Splits are speaker-disjoint** | MSWC splits are separated by speaker | Good: your test error measures generalisation to new speakers. Keep these splits and do not re-draw them. |

### 3.3 EDA checklist

- Table of clips per word and split. Plot it (bar chart, log scale).
- Distribution of `duration_s` (are they all exactly 1 s?) and of amplitude (peak, RMS) per word.
- Gender and speaker balance per split. How many clips does each speaker contribute?
- Plot a few waveforms per word. Look at where the word sits inside the 1-second clip (start, middle, end) and how much silence surrounds it.
- Plot the DFT magnitude (in dB) for a handful of examples of the same word and of different words. This is your first intuition for which frequency features may work.
- Listen to a sample of clips, especially from rare classes. Check for noise, clipping and mislabelled clips.

### 3.4 Decide your working vocabulary

A sensible plan:

1. **Stage A (digits):** `zero` … `nine`. Large, well-covered classes. Build and debug the whole pipeline here first.
2. **Stage B (full Tier 1):** add `point`, `negative`, `plus`, `minus`, `times`, `divide`, `power`, `clear`, `undo` (19 classes).
3. **Tier 2:** only if time is left, as your spec says.

For training, **cap the number of clips per class** (for example 300–500 for the big classes, all clips for the small ones) so that the classes are comparable. Decide the cap on validation. Explain this choice in the report.

## 4. Phase 2 – Preprocessing

Goal: turn each raw clip into a clean, fixed-length signal x\[n\] ready for feature extraction. Each step below is also a candidate experiment for research question 1. Start with a **baseline** and later vary it.

| Step | What to do | Class concept |
| --- | --- | --- |
| Fixed length | Pad with zeros or trim to N = 16000 samples (1 s at fs = 16 kHz) | x\[n\] as a sequence; zero-padding adds zeros to the sum |
| DC removal / normalisation | Subtract the mean; scale to unit peak or unit RMS | Basic sequence operations |
| Filtering | Butterworth band-pass or high-pass to remove DC drift and very high frequencies | Filter types, cutoff frequency at -3 dB, Butterworth order (L3) |
| Trimming to the word | Use short-time energy to find the word and crop or centre it | Moving average of x squared, see section 9 |

Tips:

- Use `scipy.signal.butter(..., output="sos")` and `sosfilt`, as in the ECG case study of Lecture 3. A causal filter adds phase shift. That is fine here, but mention it.
- **Sampling:** your clips were downsampled from 48 kHz to 16 kHz by ffmpeg. The Nyquist frequency is now 8 kHz. Use this to explain, in the report, why you do not need frequencies above 8 kHz and what aliasing would do without the anti-alias filtering during resampling.
- Plot before/after for the signal and its spectrum in dB. These figures will go straight into the report.

ADDITION: plot DFT magnitude plots for the average across all samples per word (for us to really see the differences between words, in order to help pick the features)

## 5. Phase 3 – Feature extraction

Research question 3 asks which family works best: **time-domain** or **frequency-domain**. So build the two families separately, and then combined.

### 5.1 Time-domain features (per whole word)

All of these are computed directly from x\[n\]:

- Duration of the active part (from segmentation)
- Peak amplitude and RMS
- Zero-crossing rate (ZCR)
- Short-time energy profile summarised (mean, max, standard deviation, position of the peak)
- Energy and ZCR in a few equal segments of the word (for example 4–8 segments), which captures the temporal shape

Intuition: ZCR is high for fricatives like the "s" in `six` and `plus`, and low for vowels. The temporal shape separates one-syllable words from two-syllable words like `seven`.

### 5.2 Frequency-domain features

From the DFT of a windowed signal (Lecture 3):

```latex
X[k] = \sum_{n=0}^{N-1} x[n]\,w[n]\,e^{-j2\pi kn/N}
```

with bin frequencies f\_k = k·fs/N and bin spacing Δf = fs/N.

- Magnitude spectrum in dB, grouped into **bands** (for example 10–40 equal-width or log-spaced bands) by averaging the bins in each band
- Spectral centroid, spread, and the frequency below which 85% of the energy lies
- Band energy ratios (for example 0–1 kHz vs 1–4 kHz vs 4–8 kHz)
- **Windowed segments over time:** split the word into a few overlapping frames, apply a window, compute the DFT of each, and use band energies per frame. This is just the DFT applied repeatedly to windowed segments, so it only uses Lecture 3. It keeps the time evolution of the spectrum, which a single DFT of the whole word throws away.

Use `np.fft.rfft` and `np.fft.rfftfreq`, as in the lecture. Remember:

- Frequency resolution comes from the duration of the frame, Δf = fs/N. Zero-padding only interpolates.
- Leakage happens when a frequency falls between bins. A window reduces leakage at the price of a wider peak.
- Use dB for display and for features, because speech spectra span several orders of magnitude (the "Why decibels" slide).

### 5.3 Feature sets to compare

| Set | Content |
| --- | --- |
| T | time-domain only |
| F-global | one DFT per word, band magnitudes |
| F-frames | band magnitudes per windowed frame |
| T + F | everything combined |

Standardise features (fit the scaler on train only). A random forest does not need scaling, but you may use other simple models for comparison, so keep the habit.

## 6. Phase 4 – Baseline classifier

- Start with a **random forest** (`sklearn.ensemble.RandomForestClassifier`) with fixed hyperparameters (for example 200 trees, `class_weight="balanced"`, fixed seed). Do not tune it heavily: the point of the project is the signal processing, not the classifier.
- Train on `train`, evaluate on `validation`. Report error rate, macro-F1, per-class recall and the confusion matrix.
- First get **digits only** working end to end. Then go to the full Tier 1 vocabulary.
- Also report trivial baselines (always predict the majority class, and random guess = 1/C for C classes). They give a scale for your numbers.

A good baseline configuration to freeze before experiments: DC removal, pad/trim to 1 s, Hann window, one DFT per frame, band energies in dB, random forest.

## 7. Phase 5 – Experiments (research questions 1–4)

For every experiment: change **one** factor, keep everything else at baseline, evaluate on validation, repeat with several seeds if cheap, and record the result in a table. At the end, rerun the **best** configuration (and the main comparisons) on the test set once.

### Experiment block A – Preprocessing and spectral choices (RQ1 and RQ2)

| Factor | Values to compare |
| --- | --- |
| Window type | rectangular, Hann (and one or two others available in `scipy.signal.get_window`) |
| Window / frame length | for example 10, 20, 25, 32, 64 ms, and the whole word |
| Frame overlap | 0%, 50%, 75% |
| DFT length | N equal to the frame length vs zero-padded. Expectation from L3: little gain, since zero-padding only interpolates |
| Filtering | none, high-pass, band-pass; Butterworth order 2 vs 4; different cutoffs |
| Pre-emphasis | off vs on |
| Amplitude normalisation | none, peak, RMS |
| Length handling | zero-pad vs trim vs trim-to-word (energy-based) |
| Spectrum scale | linear vs dB |
| Number of bands | for example 8, 16, 32, 64 |

For each, predict the result **before** running it, and then compare. This is what turns a table of numbers into an explanation. For example: *a short frame has a large Δf and cannot resolve harmonics, but follows the changes in the word better*.

### Experiment block B – Feature families (RQ3 and RQ4)

Compare T, F-global, F-frames and T + F from section 5.3, using the best preprocessing from block A. Report:

- Overall error rate for each
- Which classes each family is better at (for example time-domain features should help with duration-based distinctions, frequency features with phoneme content)
- Random forest feature importances, to say which individual features matter most

### Making the experiments trustworthy

- The test set is only touched in the last step.
- With rare classes, a difference of one or two clips is noise. Prefer macro-averaged metrics and say which differences are meaningful.
- Because the splits are by speaker, the gap between train and validation error shows how well the system generalises to new voices.
- Consider bootstrapped confidence intervals on the error rate. It is cheap and makes your conclusions stronger.

## 8. Phase 6 – Error analysis (RQ5 and RQ6)

This is where the report becomes interesting, and it needs time.

1. Confusion matrix on the final test set. Which pairs are confused most?
2. Look at the confused clips. Plot waveform and spectrum of correctly and incorrectly classified examples next to each other, and listen to them.
3. Group the errors by cause and give evidence for each:
   - **Acoustic similarity**, for example `one`/`point`, `five`/`nine`, `times`/`six`/`plus` (shared fricatives and similar spectra)
   - **Speaker effects**: errors by gender or speaker. Use `speaker_id` and `gender` from the metadata.
   - **Recording issues**: noise, clipping, word cut off or not centred in the 1-second clip
   - **Class imbalance and small data**: rare classes (`minus`, `undo`, `divide`, `plus`) with poor recall
   - **Feature limitations**: where the chosen features cannot capture the difference (for example, if the frames are too short or too long)
4. Connect each cause to a signal-processing explanation (resolution, leakage, filter cutoff, window length) wherever you can.
5. Be honest about limits. A clear explanation of why the system fails is worth more than a slightly better number.

## 9. Phase 7 – Segmentation and the calculator

The classifier recognises isolated 1-second words. The calculator receives a longer recording and must find the words itself.

### 9.1 Segmentation with short-time energy

1. Compute the short-time energy, which is a moving average of the squared signal:

```latex
E[n] = \frac{1}{M}\sum_{k=0}^{M-1} x^2[n-k]
```

This is an **M-point moving average** applied to x²\[n\]. It is a FIR filter with h\[n\] = 1/M for 0 ≤ n ≤ M-1, so you can analyse it with H(z) and its frequency response, as in the lectures. 2. Choose a threshold (for example a fraction of the maximum, or a multiple of the noise-floor estimate from the first 100–200 ms). 3. Mark samples above the threshold as speech. Merge gaps shorter than a minimum silence length. Discard segments shorter than a minimum word length. 4. Cut each segment, pad or trim it to the same format as the training clips (same preprocessing!), extract the same features and classify. 5. Plot the energy, the threshold and the detected segments on top of the waveform. This is a good figure for the report.

A moving average that is too long merges words, and one that is too short splits words in two. The length M is a parameter you can study, just like the others. Note also that the centred moving average is non-causal. The causal one has a lag, which you can compensate for.

### 9.2 Parser and evaluator

Keep it deliberately simple, as your spec says.

- Token mapping: digits, `point` (decimal), `negative` (unary minus), `plus`, `minus`, `times`, `divide` (and `divided` as an alias), `power`.
- `clear` resets the current expression and `undo` removes the last token.
- Operator precedence: `power` above `times`/`divide` above `plus`/`minus`. Write it as a small state machine or use a shunting-yard algorithm.
- Define behaviour for invalid sequences (two operators in a row, ending with an operator, divide by zero) and return a clear message instead of crashing.
- Write unit tests for the parser with token lists, independent from any audio.

### 9.3 Test recordings

Build two kinds of tests:

- **Synthetic:** concatenate test-set clips with silence in between (for example "seven, plus, three"). Easy to automate and the ground truth is known.
- **Real:** record yourself (and a few friends, if possible) with a phone or computer at 16 kHz mono, using a short pause between words. This is the realistic test and it exposes the domain gap with Common Voice. It is also the best way to get examples for the rare classes (`minus`, `undo`, `divide`, `plus`).

Measure at the expression level: percentage of expressions fully correct, and word error rate. Analyse the failures separately for segmentation errors and for classification errors.

## 10. Phase 8 – Report, notebook and presentation

### 10.1 Suggested report structure

1. **Introduction:** problem, spoken calculator, research questions
2. **Data:** dataset, extraction, splits, EDA findings (imbalance, missing words, speakers)
3. **Methods:** preprocessing, features (time and frequency), classifier, evaluation protocol, segmentation and parser. Link each choice to a lecture concept.
4. **Results:** experiment tables and figures for RQ1–RQ4, final test performance
5. **Error analysis:** RQ5–RQ6
6. **Application demo:** results of the end-to-end tests
7. **Conclusions and limitations:** answers to each research question in a sentence or two, and what you would do next

Write each section right after finishing the matching phase while the details are fresh. Label every figure with axes in Hz, seconds and dB.

### 10.2 Notebook and Git

- One notebook that runs top to bottom, with headings that mirror the report sections.
- Put the config (window, length, filter…) in one place and run all the experiments from it.
- Cache expensive feature extraction to disk (and keep the cache out of Git).
- Commit with meaningful messages. If you work in a group, split by phase and use branches.

### 10.3 Presentation (20%)

One slide per research question with a figure and the answer, one slide on the pipeline, one with the demo of "seven… plus… three" and one on the failure analysis. Practice the live demo and have a recorded backup.

## 11. Milestone checklist

- [ ] Loader and EDA complete (imbalance, durations, spectra of examples)
- [ ] Working vocabulary and per-class cap chosen
- [ ] Baseline preprocessing frozen
- [ ] Time-domain and frequency-domain feature functions written and tested on a single clip
- [ ] Baseline random forest on digits, evaluated on validation
- [ ] Extended to the full Tier 1 vocabulary
- [ ] Experiment block A complete, results table filled in
- [ ] Experiment block B complete, with feature importances
- [ ] Best configuration frozen, then evaluated once on test
- [ ] Confusion matrix and error analysis written
- [ ] Segmentation by short-time energy working on synthetic recordings
- [ ] Parser with unit tests
- [ ] Own recordings made and end-to-end results measured
- [ ] Report, notebook and presentation finished
- [ ] (Optional) Tier 2 words

## 12. Common pitfalls

- **Test-set leakage:** tuning anything on the test set. Even "just checking" counts.
- **Fitting scalers or selecting features on all the data** instead of train only.
- **Ignoring imbalance:** a high accuracy with 0% recall on `minus` is a failed system.
- **Different preprocessing at training and at application time:** the segmented words in the calculator must go through exactly the same pipeline as the training clips.
- **Confusing frequency resolution with zero-padding:** padding does not separate close frequencies. A longer frame does.
- **Too many changes at once:** you will not be able to explain the result.
- **Forgetting units:** convert bins to Hz with f\_k = k·fs/N before making any statement about frequency.
- **Leaving the report for last.**

## 13. Mapping from the lectures to the project

| Lecture | Concept | Where you use it |
| --- | --- | --- |
| L1 | Sampling, Nyquist, aliasing | 16 kHz clips, 8 kHz limit, anti-alias reasoning |
| L1 | LTI systems, convolution, FIR filters | Moving average for short-time energy, pre-emphasis |
| L2 | H(z) from a difference equation, poles and stability | Analysis of your own filters. Butterworth IIR filters are stable (poles inside the unit circle) |
| L3 | Frequency response H(e^jw) | Show the gain of pre-emphasis, moving average and Butterworth filters |
| L3 | DFT, bins, Δf = fs/N | All frequency features |
| L3 | Leakage and windows | Experiment block A |
| L3 | dB scale | Spectral features and plots |
| L3 | Filtering in time and frequency | Preprocessing filters |

## 14. Suggested next step

Start with Phase 1: write the loader and produce the EDA figures. When you have them (class counts, a few waveforms and spectra), bring them back and we can decide the working vocabulary, the per-class cap and the baseline pipeline together.
