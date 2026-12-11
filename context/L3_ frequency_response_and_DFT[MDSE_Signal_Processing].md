# Fundamentals of Data Science and Engineering — Lecture 3: Frequency response and the DFT

**Module of Signal Processing** · MECD01 · FCED · 2026/2027, 1st semester

Felipe Coutinho · fccoutinho@fe.up.pt · Faculdade de Engenharia da Universidade do Porto

## Introduction

### Today

1. Complex numbers
2. Frequency response
3. The discrete Fourier transform (DFT)
4. Filtering in the frequency domain
5. Case studies

### Reference

A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2009. The notation here follows this book.

### Recap

*Diagram:* $x[n]$ -> $h[n]$ -> $y[n] = x[n] * h[n]$ -> $X(z)$ -> $H(z)$ -> $Y(z) = H(z)\,X(z)$ -> Z transform -> inverse Z transform

### Recap: the 3-point moving average

| $y[n] =$ | $\tfrac13\,x[n]$ | $+\;\tfrac13\,x[n-1]$ | $+\;\tfrac13\,x[n-2]$ |
| --- | --- | --- | --- |
|  | ↓ $x[n] \to X(z)$ | ↓ delay $1 \to z^{-1}$ | ↓ delay $2 \to z^{-2}$ |
| $Y(z) =$ | $\tfrac13\,X(z)$ | $+\;\tfrac13\,z^{-1}X(z)$ | $+\;\tfrac13\,z^{-2}X(z)$ |

Divide by $X(z)$:

$$H(z) = \frac{1}{3}\left(1 + z^{-1} + z^{-2}\right)$$

Invert by inspection:

$$h[n] = \frac{1}{3}\big(\delta[n] + \delta[n-1] + \delta[n-2]\big)$$

## 1. Complex numbers

### Rectangular and polar form

$$z = a + jb, \qquad j^2 = -1$$

$$z = r\,e^{j\theta}$$

$$e^{j\theta} = \cos\theta + j\sin\theta$$

$$\underbrace{r = |z| = \sqrt{a^2 + b^2}}_{\text{magnitude}} \qquad \underbrace{\theta = \angle z, \;\; \tan\theta = b/a}_{\text{phase}}$$

*Figure: $z$; $a$; $b$; Re; Im.*

### Multiplying two complex numbers

$$z_1 z_2 = r_1 e^{j\theta_1}\; r_2 e^{j\theta_2} = \underbrace{r_1 r_2}_{\text{magnitudes multiply}}\; \underbrace{e^{j(\theta_1 + \theta_2)}}_{\text{phases add}}$$

|  | rectangular | polar |
| --- | --- | --- |
| $\textcolor{#eb6834}{z_1}$ | $\textcolor{#eb6834}{1 + j}$ | $\textcolor{#eb6834}{\sqrt2}\,e^{j\textcolor{#eb6834}{\pi/4}}$ |
| $\textcolor{#1baf7a}{z_2}$ | $\textcolor{#1baf7a}{2j}$ | $\textcolor{#1baf7a}{2}\,e^{j\textcolor{#1baf7a}{\pi/2}}$ |
| $\textcolor{#2a78d6}{z_1 z_2}$ | $(\textcolor{#eb6834}{1 + j})\,\textcolor{#1baf7a}{2j} = 2j + 2j^2$ | $\textcolor{#eb6834}{\sqrt2} \cdot \textcolor{#1baf7a}{2}\; e^{j(\textcolor{#eb6834}{\pi/4} + \textcolor{#1baf7a}{\pi/2})}$ |
|  | $= \textcolor{#2a78d6}{-2 + 2j}$ | $= \textcolor{#2a78d6}{2\sqrt2\,e^{j3\pi/4}}$ |

*Figure: $\textcolor{#eb6834}{z_1}$; $\textcolor{#1baf7a}{z_2}$; Re; Im.*

### The complex exponential

Euler's formula with $\theta = \omega n$:

$$e^{j\omega n} = \cos(\omega n) + j\sin(\omega n)$$

$$\underbrace{|e^{j\omega n}| = 1}_{\text{magnitude}} \qquad \underbrace{\angle e^{j\omega n} = \omega n}_{\text{phase}}$$

$$n \to n + 1: \quad \text{phase} + \omega$$

*Figure: $n = 0$; $n = 1$; $n = 2$; $n = 3$; $n = 4$; $n = 5$; $n = 6$; $n = 7$; Re; Im.*

## 2. Frequency response

### A complex exponential through an LTI system

Input $x[n] = \textcolor{#eb6834}{e^{j\omega n}}$, output by convolution:

$$y[n] = \sum_{k} h[k]\,x[n-k]$$

Substitute $x[n-k] = e^{j\omega(n-k)} = \textcolor{#eb6834}{e^{j\omega n}}\,e^{-j\omega k}$:

$$y[n] = \sum_{k} h[k]\,\textcolor{#eb6834}{e^{j\omega n}}\,e^{-j\omega k}$$

$\textcolor{#eb6834}{e^{j\omega n}}$ does not depend on $k$:

$$y[n] = \textcolor{#eb6834}{e^{j\omega n}}\;\underbrace{\textcolor{#2a78d6}{\sum_{k} h[k]\,e^{-j\omega k}}}_{\textcolor{#2a78d6}{H(e^{j\omega})}}$$

$$y[n] = \textcolor{#2a78d6}{H(e^{j\omega})}\;\textcolor{#eb6834}{e^{j\omega n}}$$

$\textcolor{#2a78d6}{H(e^{j\omega})}$: the **frequency response**

### Gain and phase shift

$$H(e^{j\omega}) = \textcolor{#2a78d6}{|H|}\,e^{j\textcolor{#1baf7a}{\angle H}}$$

$$y[n] = H(e^{j\omega})\,e^{j\omega n} = \textcolor{#2a78d6}{|H|}\,e^{j(\omega n + \textcolor{#1baf7a}{\angle H})}$$

Real part, for real $h[n]$:

$$\cos(\omega n) \;\longrightarrow\; \underbrace{\textcolor{#2a78d6}{|H|}}_{\text{gain}}\cos(\omega n + \underbrace{\textcolor{#1baf7a}{\angle H}}_{\text{phase shift}})$$

### Link to the transfer function

Transfer function (Lecture 2):

$$H(z) = \sum_{k} h[k]\,z^{-k}$$

$$H(e^{j\omega}) = \sum_{k} h[k]\,e^{-j\omega k} = H(z)\Big|_{z = e^{j\omega}}$$

$|e^{j\omega}| = 1$: the unit circle

$\omega\colon 0 \to \pi$ (fastest), $\;z\colon 1 \to -1$

*Figure: $e^{j\omega}$; $\omega$; Re; Im.*

### Example: 3-point moving average

$$H(z) = \tfrac13\left(1 + z^{-1} + z^{-2}\right) \quad\xrightarrow{\;z \,=\, e^{j\omega}\;}\quad H(e^{j\omega}) = \tfrac13\left(1 + e^{-j\omega} + e^{-j2\omega}\right)$$

Factor out the middle term:

$$H(e^{j\omega}) = \tfrac13\,\textcolor{#1baf7a}{e^{-j\omega}}\left(e^{j\omega} + 1 + e^{-j\omega}\right)$$

Euler: $\;e^{j\omega} + e^{-j\omega} = 2\cos\omega$

$$H(e^{j\omega}) = \textcolor{#2a78d6}{\tfrac13\,(1 + 2\cos\omega)}\;\textcolor{#1baf7a}{e^{-j\omega}}$$

$$\textcolor{#2a78d6}{|H(e^{j\omega})| = \tfrac13\,|1 + 2\cos\omega|}$$

$$\textcolor{#1baf7a}{\angle H(e^{j\omega}) = -\omega}$$

### Example, continued

*Figure: $|H(e^{j\omega})|$ versus $\omega/\pi$.*

Gain decreases as $\omega$ increases: a **low-pass filter**

*Figure: $\angle H(e^{j\omega})\,/\,\pi$ versus $\omega/\pi$.*

Phase $= -\omega$: $\;\cos(\omega n) \to \cos\big(\omega(n - 1)\big)$

Phase jump at $2\pi/3$: sign change

### A sinusoid through the moving average

## 3. The discrete Fourier transform

### From systems to signals

**System** $h[n]$

$$H(e^{j\omega}) = \sum_{k} h[k]\,e^{-j\omega k}$$

**Signal** $x[n]$

$$X(e^{j\omega}) = \sum_{n} x[n]\,e^{-j\omega n}$$

$X(e^{j\omega})$: the **discrete-time Fourier transform (DTFT)** of $x[n]$

- $\textcolor{#2a78d6}{|X(e^{j\omega})|}$: large at the frequencies in $x[n]$
- $\textcolor{#1baf7a}{\angle X(e^{j\omega})}$: their phases

### Sampling the DTFT

> $$\text{DTFT:}\quad X(e^{j\omega}) = \underbrace{\sum_{n=-\infty}^{\infty}}_{\text{infinitely many terms}} x[n]\,e^{-j\omega n}$$

$$\Big\downarrow \quad N \text{ samples of } x[n], \quad \textcolor{#2a78d6}{\omega_k = 2\pi k/N}$$

$$\text{DFT:}\quad X[k] = \underbrace{\sum_{n=0}^{N-1}}_{N \text{ terms}} x[n]\,e^{-j\textcolor{#2a78d6}{\omega_k} n}$$

*Figure: $2\pi/N$; $k = 0$; $k = 1$; $k = 2$; $k = 3$; $k = 4$; $k = 5$; $k = 6$; $k = 7$; Re; Im.*

### Magnitude spectrum

$f_s = 100$ Hz, $N = 100$ samples

### The DFT in Python

```python
import numpy as np
fs = 100                            # Hz
n = np.arange(100)                  # N = 100 samples
x = np.cos(2 * np.pi * 5 * n / fs)  # 5 Hz
X = np.fft.rfft(x)
f = np.fft.rfftfreq(len(x), d=1 / fs)  # Hz
```

$$X[k] = \sum_{n=0}^{N-1} x[n]\,e^{-j2\pi kn/N}$$

```python
mag = np.abs(X)
phase = np.angle(X)
```

$$X[k] = \textcolor{#2a78d6}{|X[k]|}\,e^{j\textcolor{#1baf7a}{\angle X[k]}}$$

```python
x_back = np.fft.irfft(X, n=len(x))
```

$$x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k]\,e^{j2\pi kn/N}$$

**FFT** inside `rfft`: $\;N^2 \to N\log_2 N$ operations. $\;N = 10^6$: $\;10^{12} \to 2 \times 10^7$

### Bin frequencies

$\omega_k = 2\pi k/N$ and $\omega = 2\pi f/f_s$ (Lecture 1):

$$\frac{2\pi k}{N} = \frac{2\pi f_k}{f_s} \;\;\Rightarrow\;\; f_k = k\,\frac{f_s}{N}$$

**Bin** $k$: frequency $f_k = k\,f_s/N$

**Bin spacing** $\textcolor{#2a78d6}{\Delta f = f_s/N}$

*Figure: $f$; $k$; $f_k$; $0$; $1$; $2$; $3$; $4$; $5$; $\Delta f$; $2\Delta f$; $3\Delta f$; $4\Delta f$; $5\Delta f$.*

In the examples so far, $f_s = N = 100$: $\;\textcolor{#2a78d6}{\Delta f = 1}$ Hz.

### Example: frequency resolution

$$x[n] = \cos(2\pi \cdot 19\, n/f_s) + \cos(2\pi \cdot 21\, n/f_s), \qquad f_s = 100 \text{ Hz}$$

$N = 100$: $\;\Delta f = 100/100 = \textcolor{#2a78d6}{1}$ Hz

*Figure: $|X[k]|$ versus frequency (Hz).*

$N = 20$: $\;\Delta f = 100/20 = \textcolor{#2a78d6}{5}$ Hz

*Figure: $|X[k]|$ versus frequency (Hz).*

$k = f/\Delta f$: $\;3.8$ and $4.2$, both $\approx 4$

$\textcolor{#2a78d6}{\Delta f}$: the **frequency resolution**. Frequencies closer than $\Delta f$ merge into one peak.

### Example: aliasing

$$x_c(t) = \frac{\sin(2\pi B t)}{2\pi B t}$$

*Figure: $x_c(t)$ versus time (s).*

*Figure: $|X_c(f)|$ versus frequency (Hz) — $B = 20$ Hz.*

Sampling theorem: no aliasing if $f_s > 2B = 40$ Hz

### Example: aliasing, two sampling rates

$$x[n] = x_c(n/f_s)$$

$f_s = 100$ Hz $> 2B$

*Figure: $|X[k]|$ versus frequency (Hz) — $B$; $f_s/2$.*

$f_s = 30$ Hz $< 2B$

*Figure: $|X[k]|$ versus frequency (Hz) — $f_s/2$.*

$f \to f_s - f$: $\;[15, 20] \to \textcolor{#2a78d6}{[10, 15]}$ Hz

### Zero-padding

$$\underbrace{x[0], \dots, x[N-1]}_{N \text{ samples}},\; \underbrace{0, \dots, 0}_{L - N \text{ zeros}}$$

Zeros add $0$ to the sum $\;\Rightarrow\;$ same $X(e^{j\omega})$, sampled at $L$ points

Zero-padding interpolates the curve. $19$ and $21$ Hz stay merged.

### More samples

$N$ samples of the signal instead of zeros, $\;f_s = 100$ Hz

Measuring the signal for longer improves $\Delta f$.

### Decibels

$$A_{\text{dB}} = 20\log_{10}\underbrace{(A/A_{\text{ref}})}_{\text{amplitude ratio}}$$

$$A_{\text{ref}} = \text{largest peak} \;\Rightarrow\; \text{peak at } 0 \text{ dB}$$

$\log_{10}(10^p) = p$

$20\log_{10}(10) = 20\log_{10}(10^{1}) = 20 \cdot 1 = +20$ dB

$20\log_{10}(0.001) = 20\log_{10}(10^{-3}) = 20 \cdot (-3) = -60$ dB

*Diagram:* A/Aref -> linear -> 10 -> 1 -> 0.001, 0.01, 0.1

*Diagram:* A/Aref -> linear -> 10 -> 1 -> 0.001, 0.01, 0.1 -> dB -> logarithmic -> +20 -> 0 -> −20 -> −40 -> −60 -> ×10 = +20 dB

### Why decibels

$$x[n] = \cos(2\pi \cdot 10\,n/f_s) + 0.1\cos(2\pi \cdot 25\,n/f_s) + 0.001\cos(2\pi \cdot 40\,n/f_s)$$

Linear

*Figure: $|X[k]|$ versus frequency (Hz) — $\times 1$; $\times 0.1$; $\times 0.001$.*

Logarithmic

*Figure: dB versus frequency (Hz) — $\times 1$; $\times 0.1$; $\times 0.001$.*

### Leakage

$x[n] = \cos(2\pi f_0\, n/f_s)$, $\;f_s = 100$ Hz, $\;N = 100 \;\Rightarrow\; \Delta f = 1$ Hz

**Leakage**: $f_0$ between two bins $\;\Rightarrow\;$ $|X[k]| \neq 0$ at every $k$

Why: the DFT sees the signal as periodic. This causes discontinuities on the boundaries.

### The Hann window

$$w[n] = \tfrac12\big(1 - \cos(2\pi n/N)\big), \qquad n = 0, \dots, N - 1$$

*Figure: $n$ — Hann; rectangular, $w[n] = 1$.*

*Figure: $n$ — $x[n]$; $x[n]\,w[n]$.*

$x[n]\,w[n] \to 0$ at both ends $\;\Rightarrow\;$ the end joins the start

```python
from scipy.signal import get_window
X = np.fft.rfft(x * get_window("hann", len(x)))
```

### Windowing

- **Hann**: less leakage, wider peak $\;\Rightarrow\;$ a weak peak next to a strong one
- **Rectangular**: narrow peak $\;\Rightarrow\;$ close peaks of similar size

## 4. Filtering in the frequency domain

### Filtering in six steps

- **1  Signal** — $x[n]$

- **2  FFT** — $X[k]$

- **3  What to keep** — $f < 6$ Hz

- **4  Filter** — $|H(e^{j\omega})|$

- **5  Multiply** — $H(e^{j\omega_k})\,X[k]$

- **6  Inverse FFT** — $y[n]$

$$Y(z) = H(z)\,X(z) \;\;\xrightarrow{\;z \,=\, e^{j\omega}\;}\;\; Y(e^{j\omega}) = \textcolor{#2a78d6}{H(e^{j\omega})}\,X(e^{j\omega})$$

Step 5 applies $\cos(\omega n) \to \textcolor{#2a78d6}{|H|}\cos(\omega n + \angle H)$ to every frequency at once

### Filter types

Step 4: $|H(e^{j\omega})|$ sets which frequencies stay, $\;f_s = 100$ Hz

- **Low-pass** — *Figure: $f$ (Hz) — $f_c$.* keeps $f < f_c$

- **High-pass** — *Figure: $f$ (Hz) — $f_c$.* keeps $f > f_c$

- **Band-pass** — *Figure: $f$ (Hz) — $f_1$; $f_2$.* keeps $f_1 < f < f_2$

- **Band-stop** — *Figure: $f$ (Hz) — $f_1$; $f_2$.* removes $f_1 < f < f_2$

$f_c$, $f_1$, $f_2$: **cutoff frequencies**, $\;|H| = 1/\sqrt2 \approx 0.71$, or $-3$ dB

**Butterworth** filters of **order** $4$: higher order $\to$ sharper drop at the cutoff

### Filtering four signals

## 5. Case studies

## Case study: electricity consumption

### The data

> **Which cycles drive this household's power use?**

Data: G. Hébrail and A. Bérard, Individual household electric power consumption, UCI Machine Learning Repository, CC BY 4.0.

### The spectrum

$f_s = 24$ per day, $\;N = 672$ samples

### Rebuilding from the peaks

$$Y[k] = \begin{cases} X[k], & k = 0 \text{ or a peak} \\ 0, & \text{otherwise} \end{cases} \;\xrightarrow{\;\normalsize\text{inverse DFT}\;}\; y[n]$$

### The answer

| $f$ | $1$ per day | $2$ per day | $1/7$ per day |
| --- | --- | --- | --- |
| $1/f$ | $24$ h | $12$ h | $7$ days |

## Case study: denoising speech

### A noisy clip

> **Clean speech back from a noisy clip?**

Speech: LibriSpeech test-clean 672-122797-0000, 16 kHz, V. Panayotov et al., ICASSP 2015, CC BY 4.0.

### The spectrum

DFT of the whole clip, Hann window

### Filtering

## Case study: heart rate from an ECG

### Counting beats

> **What is the heart rate?**

Data: MIT-BIH Arrhythmia Database, no. 208, lead MLII, 360 Hz, via scipy.datasets.electrocardiogram().

### Where the drift sits

$|X[k]|$ of the $20$ s, Hann window

### Removing the drift

```python
sos = butter(2, 0.5, btype="highpass", fs=360, output="sos")
y = sosfilt(sos, x)
```

## Summary

- Frequency response: $H(e^{j\omega}) = H(z)\big|_{z = e^{j\omega}}$, gain $|H|$ and phase $\angle H$
- DFT: $N$ samples of the DTFT, bin $k$ at $f_k = k\,f_s/N$, spacing $\Delta f = f_s/N$
- Resolution comes from duration; zero-padding only interpolates
- Off-bin frequencies leak; a window trades a wider peak for less leakage
- Filtering multiplies the spectrum: $Y(e^{j\omega}) = H(e^{j\omega})\,X(e^{j\omega})$
