[needs review first]

Goal: turn each raw clip into a clean, fixed-length signal x[n] ready for feature extraction. 

### 1. Fixed Length ($N = 16000$): **Pad with Zeros (and Trim if Longer)**

**Better choice:** **Pad shorter clips with zeros** (and trim any oversized clips) rather than filtering out clips where $N \neq 16000$.

* **Why:** In your training set, only 14 clips deviate from 16,000 samples, and their minimum length is 15,488 samples (~0.968 s)—meaning they are missing at most ~32 ms at the edges. Discarding non-16,000 clips wastes valid data (especially critical when classes like `'minus'` have only 24 clips and `'undo'` has 54) and leaves your pipeline unable to handle variable-length clips in validation, test, or live inference.


* **How to do it:** If `len(x) < 16000`, pad symmetrically (half before, half after) or at the end with zeros after DC removal. If `len(x) > 16000`, center-crop to 16,000 samples.

---

### 2. DC Removal & Normalization: **Subtract Mean $\rightarrow$ Scale to Unit RMS**

**Better choice:** **Subtract the mean**, then **scale to unit RMS** (with a small floor $\epsilon \approx 10^{-8}$ to prevent division by zero).

* **Why Unit RMS beats Unit Peak:**
* **Peak normalization** is dictated by the single largest sample in the clip. A single microphone pop, click, or plosive spike will shrink the entire spoken word down to a tiny amplitude.
* **RMS normalization** equalizes average signal power across speakers and microphone distances, producing much more consistent spectral/MFCC energy distributions.


* **Watch out for near-silent clips:** Your notebook statistics show `rms_min` dropping as low as `0.000415` (`'plus'`) and `0.000522` (`'eight'`) compared to a `rms_max` of `0.3318`. Scaling a pure-noise or dead-mic clip up to unit RMS will amplify background hiss—inspect clips with `rms < 0.002` to verify they actually contain speech.



---

### 3. Filtering: **Zero-Phase Butterworth Band-Pass ($80\text{ Hz} – 7500\text{ Hz}$)**

**Better choice:** A **4th-order Butterworth band-pass filter** applied with `scipy.signal.sosfiltfilt` (zero-phase filtering).

* **Why Band-Pass beats High-Pass:**
* **Lower cutoff ($80\text{ Hz}$):** Eliminates DC drift, low-frequency room rumble, and breath/handling noise without cutting into fundamental vocal pitch ($F_0$ is roughly $85\text{–}180\text{ Hz}$ for male voices and $165\text{–}255\text{ Hz}$ for female voices).
* **Upper cutoff ($7500\text{ Hz}$ at $f_s = 16000\text{ Hz}$):** Strips high-frequency sensor hiss right below the $8000\text{ Hz}$ Nyquist limit while preserving the $4\text{–}7.5\text{ kHz}$ band needed to distinguish fricatives and stops (`/s/`, `/f/`, `/z/`, `/t/` in words like *"six"*, *"seven"*, *"zero"*, and *"times"*).
* **`sosfiltfilt`:** Running the filter forward and backward eliminates phase distortion and prevents time-shifting the waveform.



---

### 4. Trimming to the Word: **Optional (Depends on Your Model), and Why $N = 16000$ Still Matters**

#### Why do we need $N = 16000$ if we trim?

Feature extractors and classifiers (CNNs, MLPs, SVMs) expect **fixed-dimensional input tensors**—every clip must generate the exact same number of STFT/MFCC time frames, which requires a uniform sample count ($N = 16000$).

When you "trim" in a fixed-length pipeline, you **do not** output a shorter variable-length array. Instead, you use short-time energy to find the start and end of the spoken word, **center that word inside a 16,000-sample buffer**, and zero-pad the remaining margins on both sides.

### Recommended Pipeline Order

Apply these steps in exact sequence so earlier artifacts don't distort later calculations:

1. **Band-pass filter** (`sosfiltfilt`, $80\text{–}7500\text{ Hz}$) $\rightarrow$ removes rumble and high-frequency noise first.
2. **Subtract mean** (`x = x - np.mean(x)`) $\rightarrow$ guarantees exact zero DC offset.
3. **Standardize length to $N = 16000$** $\rightarrow$ pad short clips (or center the active speech window inside a zero-padded 16,000-sample array).
4. **Normalize to unit RMS** (`x = x / (np.sqrt(np.mean(x**2)) + 1e-8)`) $\rightarrow$ computes clean speech energy without DC bias.