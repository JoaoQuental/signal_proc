# Fundamentals of Data Science and Engineering — Lecture 1: Signals, sampling and LTI systems

**Module of Signal Processing** · MECD01 · FCED · 2026/2027, 1st semester

Felipe Coutinho · fccoutinho@fe.up.pt · Faculdade de Engenharia da Universidade do Porto

## Module of Signal Processing

### Objectives

- Fundamental concepts, techniques and tools to **analyse and design** with discrete-time signals and systems
- Learned through exercises that demonstrate the theory, and a mini-project
- Goal: extract features from signals that a model can use

### Evaluation

The course grade is the **average of three components**: Statistics, Databases and Signal processing. Each component needs at least **40%** to pass.

$$\text{Class}_{SP} = 0.5\,E + 0.5\,\min(P,\ E+5)$$

$E$ = written exam  ·  $P$ = mini-project

### Mini-project

### What each group does

1. Load and preprocess a dataset
2. Exploratory data analysis
3. Features in the time domain and the frequency domain
4. Fit a classifier or a clustering algorithm
5. Interpret the results and iterate

### Grading

Half of the component, capped at exam + 5:

- 40% technical quality
- 40% report
- 20% presentation

### Deliverables

Report, code and an in-person presentation. One well-structured notebook under Git supports all three.

### Examples of mini-projects from past years

- **Geophysics** — Wind data from the Southern Ocean: summer of 2016-2017
- **Biomedical** — Electrocardiogram: signal processing and feature extraction
- **Audio** — FFT feature extraction for multi-class emotional speech recognition using neural networks
- **Audio** — Spoken digits: signal feature extraction and clustering
- **Biomedical** — Extraction of features from EEG signals to detect ADHD
- **Biomedical** — Analysis of body sway signals when listening to music in a virtual reality environment
- **Audio** — Genre music signal processing and classification
- **Sensors** — Walking styles identification by a signal processing approach
- **Industry** — Blasting signals: an analysis of detonation signals and feature extraction
- **Industry** — Signal feature extraction for monitoring an induction furnace
- **Finance** — Analysis of the volatility of the 10 largest companies in the S&P 500
- **Sensors** — Formula 1 power unit signal processing and feature extraction

### Program: three lectures of three hours

| Lecture | Topics |
| --- | --- |
| **1 · Today** | Discrete-time signals, sampling and aliasing, systems and their properties, LTI systems and convolution, FIR and IIR |
| 2 | Discrete Fourier transform, FFT, spectra, leakage and windows, spectrograms |
| 3 | Frequency response, Z transform, FIR and IIR filter design, discrete equivalents of continuous filters |

## Introduction

### What is a signal? A quantity that carries information and varies with time or space

### How do we define processing?

Signal processing turns raw measurements into something a person or a model can use. Typical operations:

- **Representing** and **filtering**
- **Coding** and **transmitting**
- **Estimating**, **detecting** and **inferring**
- **Recognising** and **synthesising**

They run on analog or digital devices, as software, hardware or firmware.

## Motivation

### Where signal processing sits in a data pipeline

## Introduction

### Application fields

- **Audio and speech** — recognition, synthesis, compression
- **Biomedical** — ECG, EEG, MRI
- **Sensors and IoT** — activity, vibration, predictive maintenance
- **Images and video** — filtering, compression, detection
- **Communications** — modulation, coding, equalisation
- **Control and robotics** — perception, navigation, feedback
- **Geophysics** — seismology, sonar, radar
- **Finance** — volatility, trend extraction

### Today

1. Discrete-time signals
2. Sampling, aliasing and the Nyquist rate
3. Discrete-time systems and their properties
4. LTI systems: impulse response, convolution, FIR and IIR

### Reference

A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2009. The notation here follows this book.

## 1. Discrete-time signals

### Sampling a continuous signal

$$x[n] = x_c(nT),\qquad n \in \mathbb{Z}$$

- $x_c(t)$: continuous-time signal
- $T$: time between samples
- $f_s = 1/T$: sampling rate
- $x[n]$: the sequence of samples, one number for each integer $n$

### Basic sequences

- $\delta[n] = \begin{cases} 1 & n = 0 \\ 0 & n \neq 0 \end{cases}$
- $u[n] = \begin{cases} 1 & n \geq 0 \\ 0 & n < 0 \end{cases}$
- $x[n] = a^n\,u[n]$, with $a = 0.85$
- $x[n] = A \sin(\omega_0 n + \varphi)$

### Exponential sequence

### The unit sample and its shifts

$$\delta[n-k] = \begin{cases} 1 & n = k \\ 0 & n \neq k \end{cases}$$

- $\delta[n-k]$ is $\delta[n]$ moved to position $n = k$
- $k > 0$ moves it to the right
- $k < 0$ moves it to the left
- $A\,\delta[n-k]$ has height $A$ at $n = k$

### A sequence as a sum of scaled, shifted unit samples

$$x[n] = \sum_{k=-\infty}^{\infty} x[k]\,\delta[n-k]$$

- $\delta[n-k]$: the unit sample moved to position $k$
- $x[k]$: its weight
- Any sequence can be written this way

### Sinusoidal sequences

$$x[n] = A\cos(\omega_0 n + \varphi)$$

- $A$: amplitude
- $\varphi$: phase, in radians
- $n$: sample number
- $\omega_0$: frequency, in radians per sample

A sinusoid of $f$ Hz sampled at $f_s$ has $\omega_0 = 2\pi f / f_s$.

### Periodic sequences

$$x[n+N] = x[n]\quad\text{for all } n$$

$\cos(\omega_0 n)$ is periodic if and only if

$$\frac{\omega_0}{2\pi} = \frac{p}{q}$$

for integers $p$ and $q$. The period is $N = q$ when $p/q$ is in lowest terms.

### Frequency in discrete time

$$\cos\big((\omega_0 + 2\pi k)\,n\big) = \cos(\omega_0 n),\quad k \in \mathbb{Z}$$

- Frequencies $2\pi$ apart give identical sequences
- The range $-\pi \le \omega_0 \le \pi$ covers every distinct sequence
- $\omega_0 = \pi$ gives $+1, -1, +1, \dots$, the fastest oscillation

## 2. Sampling of continuous-time signals

### Periodic sampling

*Diagram:* xc(t) -> C/D -> x[n] -> sampling period T -> x[n] = xc(nT)

- The **C/D converter** reads $x_c(t)$ every $T$ seconds
- Sampling rate: $f_s = 1/T$ in Hz, or $\Omega_s = 2\pi/T$ in rad/s
- The values between samples are discarded

### Aliasing: different frequencies, identical samples

### Sampling theorem

> **Theorem.** If $x_c(t)$ has no frequency components above $B$, then $x_c(t)$ is fully determined by its samples $x[n] = x_c(nT)$ whenever $f_s = 1/T > 2B$.

- $f_s/2$ is the **Nyquist frequency**
- A component above $f_s/2$ shows up at a lower, false frequency: **aliasing**
- In practice, choose $f_s$ with margin and remove high frequencies before sampling

### Aliasing in video: the wagon wheel

### Digital processing of analog signals

*Diagram:* xc(t) -> Anti-alias -> filter -> C/D -> (ADC) -> Discrete-time -> system -> D/C -> (DAC) -> Reconstruction -> yr(t) -> T -> x[n]

- The **anti-alias filter** removes components above $f_s/2$ before sampling
- The **discrete-time system** does the processing: the rest of this module
- The D/C converter and reconstruction filter are needed only when the output must be a physical signal
- In a data pipeline you ingest and process $x[n]$

## 3. Discrete-time systems

### A system maps an input sequence to an output sequence

*Diagram:* x[n] -> System T -> y[n]

$$y[n] = T\{x[n]\}$$

- $x[n]$: the input sequence
- $y[n]$: the output sequence
- $T\{\cdot\}$: the rule that turns one into the other
- Examples: a delay, a gain, a moving average

### Examples of systems

### Linearity: scaling

$$T\{a\,x[n]\} = a\,T\{x[n]\}$$

Scale the input and the output is scaled by the same factor.

### Example: scaling holds

$y[n] = x[n] - x[n-1]$

$$\begin{aligned} T\{a\,x[n]\} &= a\,x[n] - a\,x[n-1] \\ &= a\,T\{x[n]\} \end{aligned}$$

### Counterexample: scaling fails

$y[n] = 2\,x[n] + 1$

$$\begin{aligned} T\{a\,x[n]\} &= 2a\,x[n] + 1 \\ a\,T\{x[n]\} &= 2a\,x[n] + a \end{aligned}$$

The two sides differ unless $a = 1$.

### Linearity: addition

$$T\{x_1[n] + x_2[n]\} = T\{x_1[n]\} + T\{x_2[n]\}$$

Add two inputs and the output is the sum of the two outputs.

### Example: addition holds

$y[n] = x[n] - x[n-1]$

$$\begin{aligned} &T\{x_1[n] + x_2[n]\} \\ &= x_1[n] + x_2[n] - x_1[n-1] - x_2[n-1] \\ &= T\{x_1[n]\} + T\{x_2[n]\} \end{aligned}$$

### Counterexample: addition fails

$y[n] = x[n]^2$

$$\begin{aligned} &T\{x_1[n] + x_2[n]\} \\ &= x_1[n]^2 + 2\,x_1[n]\,x_2[n] + x_2[n]^2 \\ &T\{x_1[n]\} + T\{x_2[n]\} \\ &= x_1[n]^2 + x_2[n]^2 \end{aligned}$$

The cross term $2\,x_1[n]\,x_2[n]$ is extra.

### Linearity: the general form

$$T\{a\,x_1[n] + b\,x_2[n]\} = a\,T\{x_1[n]\} + b\,T\{x_2[n]\}$$

A system is **linear** when scaling and addition both hold.

### Example: linear

$y[n] = x[n] - x[n-1]$

$$\begin{aligned} &T\{a\,x_1[n] + b\,x_2[n]\} \\ &= a\,(x_1[n] - x_1[n-1]) + b\,(x_2[n] - x_2[n-1]) \\ &= a\,T\{x_1[n]\} + b\,T\{x_2[n]\} \end{aligned}$$

### Counterexample: not linear

$y[n] = x[n]^2$

$$\begin{aligned} &T\{a\,x_1[n] + b\,x_2[n]\} \\ &= a^2 x_1[n]^2 + 2ab\,x_1[n]\,x_2[n] + b^2 x_2[n]^2 \\ &a\,T\{x_1[n]\} + b\,T\{x_2[n]\} \\ &= a\,x_1[n]^2 + b\,x_2[n]^2 \end{aligned}$$

### Time invariance

$$y[n] = T\{x[n]\} \;\Longrightarrow\; y[n-n_0] = T\{x[n-n_0]\}$$

Delay the input by $n_0$ and the output is delayed by $n_0$. Compare route A with route B.

### Memoryless, causal and stable systems

### Memoryless

$y[n]$ depends only on $x[n]$ at the same $n$. Example: $y[n] = x[n]^2$.

### Causal

$y[n]$ depends on present and past inputs only. Example: $y[n] = x[n] - x[n-1]$.

### Stable

Every bounded input produces a bounded output (BIBO). Example: $y[n] = \tfrac{1}{2}\big(x[n] + x[n-1]\big)$.

### Properties of common systems: decide, then click to check

### Example: M-point moving average

$$y[n] = \frac{1}{M}\sum_{k=0}^{M-1} x[n-k]$$

- Memoryless: no
- Linear: yes
- Time invariant: yes
- Causal: yes
- Stable: yes

### Example: centered moving average

$$y[n] = \frac{1}{2L+1}\sum_{k=-L}^{L} x[n-k]$$

- Memoryless: no
- Linear: yes
- Time invariant: yes
- Causal: no
- Stable: yes
- Can't be used for online processing
- Output has no lag

## 4. Linear time-invariant (LTI) systems

### The impulse response

A system that is **linear** and **time invariant** is an **LTI system**.

Its **impulse response** is the output for a unit sample input:

$$h[n] = T\{\delta[n]\}$$

### The impulse response gives the output for every input

*Diagram:* x[n] -> h[n] -> y[n]

$$y[n] = \sum_{k=-\infty}^{\infty} x[k]\,h[n-k] = x[n] * h[n]$$

This is the **convolution sum**.

> The impulse response $h[n]$ determines the output for every input.

**Show the derivation**

**Ingredients**

- The impulse response: $h[n] = T\{\delta[n]\}$
- Time invariance applied to the unit sample: $T\{\delta[n-k]\} = h[n-k]$
- Linearity, for sums and scale factors: $T\{\sum_k c_k\,x_k[n]\} = \sum_k c_k\,T\{x_k[n]\}$

**Derivation**

$$\begin{aligned}
y[n] &= T\{x[n]\} \\
&= T\Big\{\sum_{k=-\infty}^{\infty} x[k]\,\delta[n-k]\Big\} && \text{write the input as shifted unit samples} \\
&= \sum_{k=-\infty}^{\infty} x[k]\,T\{\delta[n-k]\} && \text{linearity: the weights } x[k] \text{ are constants in } n \\
&= \sum_{k=-\infty}^{\infty} x[k]\,h[n-k] && \text{time invariance} \\
&= x[n] * h[n] && \text{definition of convolution}
\end{aligned}$$

### Convolution, one output sample at a time

### Cascade and parallel connections

*Diagram:* $h_1[n]$ -> $h_2[n]$ -> $h_1[n] * h_2[n]$ -> $h_1[n] + h_2[n]$ -> x[n] -> y[n] -> Cascade (or serial) -> Parallel

### FIR filters: finite impulse response

If $h[n]$ is zero outside $0 \le n \le M-1$, the system is an **FIR** filter:

$$y[n] = \sum_{k=0}^{M-1} b_k\,x[n-k],\qquad h[n] = b_n$$

- The rolling mean has $b_k = 1/M$ for $k \in \{0, 1, \dots, M-1\}$
- For $M = 4$: $y[n] = \tfrac{1}{4}\big(x[n] + x[n-1] + x[n-2] + x[n-3]\big)$
- A convolutional layer in a CNN is a bank of FIR filters with learned coefficients

*Figure: $h[n]$ versus $n$.*

### IIR filters: infinite impulse response

If $h[n]$ is nonzero for infinitely many $n$, the system is an **IIR** filter:

$$y[n] = \sum_{k=1}^{N} a_k\,y[n-k] + \sum_{k=0}^{M-1} b_k\,x[n-k]$$

- The accumulator has $a_1 = 1$ and $b_0 = 1$
- For the accumulator: $y[n] = y[n-1] + x[n]$, and $h[n] = u[n]$

*Figure: $h[n]$ versus $n$.*

### Example: feedback and stability

$$y[n] = a\,y[n-1] + x[n]$$

- Impulse response: $h[n] = a^n u[n]$
- This is an **IIR** filter
- Stable when $|a| < 1$

*Diagram:* x[n] -> y[n] -> delay -> a

### Difference equations

Every LTI system can be written as a difference equation:

$$y[n] = \sum_{k=1}^{N} a_k\,y[n-k] + \sum_{m=0}^{M-1} b_m\,x[n-m]$$

- All $a_k = 0$: the output is a weighted sum of inputs. This is an FIR filter
- Some $a_k \neq 0$: the output uses past outputs (feedback). This is an IIR filter

| System | Difference equation | $h[n]$ |
|---|---|---|
| 3-point moving average | $y[n] = \tfrac{1}{3}\big(x[n] + x[n-1] + x[n-2]\big)$ | finite: FIR |
| Accumulator | $y[n] = y[n-1] + x[n]$ | infinite: IIR |
| First-order feedback | $y[n] = a\,y[n-1] + x[n]$ | infinite: IIR |

### Smoothing with an FIR and with an IIR filter

## Summary

- A **discrete-time signal** is a sequence $x[n] = x_c(nT)$. Frequencies $2\pi$ apart give the same sequence
- **Sampling theorem**: $f_s > 2B$. Components above $f_s/2$ alias to false lower frequencies
- A system can be **memoryless**, **linear**, **time invariant**, **causal** and **stable**
- An **LTI system** is described by $h[n]$, and its output is $y[n] = x[n] * h[n]$
- **Difference equations** give FIR filters (inputs only) and IIR filters (feedback)
