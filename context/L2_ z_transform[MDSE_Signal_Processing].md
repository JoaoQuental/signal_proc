# Fundamentals of Data Science and Engineering — Lecture 2: The Z transform

**Module of Signal Processing** · MECD01 · FCED · 2026/2027, 1st semester

Felipe Coutinho · fccoutinho@fe.up.pt · Faculdade de Engenharia da Universidade do Porto

## Introduction

### Today

1. The Z transform
2. The convolution theorem
3. The inverse Z transform: inspection and partial fractions
4. Transfer function and difference equations
5. Poles and stability

### Reference

A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2009. The notation here follows this book.

### Recap

- An LTI system is described by its impulse response $h[n]$
- The output is the convolution $y[n] = x[n] * h[n]$
- An LTI system can also be described by a difference equation
- Computing a convolution by hand is a bit complicated

## 1. The Z transform

### Definition

$$X(z) = \sum_{n=-\infty}^{\infty} x[n]\,z^{-n}$$

- $x[n]$ lives in the time domain, indexed by the integer $n$
- $X(z)$ lives in the $z$ domain: a function of the complex variable $z$
- We write $x[n] \;\longleftrightarrow\; X(z)$

### Pairs to know

| $x[n]$ | $X(z)$ | ROC |
|---|---|---|
| $\delta[n]$ | $1$ | all $z$ |
| $\delta[n-k]$ | $z^{-k}$ | all $z$ except $0$ |
| $a^n u[n]$ | $\dfrac{1}{1 - a z^{-1}}$ | $\lvert z\rvert > \lvert a\rvert$ |
| $u[n]$ | $\dfrac{1}{1 - z^{-1}}$ | $\lvert z\rvert > 1$ |

**How can we derive these results?**

For $x[n] = a^n u[n]$, the sum is a geometric series in $a z^{-1}$:

$$X(z) = \sum_{n=0}^{\infty} a^n z^{-n} = \sum_{n=0}^{\infty} (a z^{-1})^n = \frac{1}{1 - a z^{-1}}$$

It converges when $|a z^{-1}| < 1$, that is $|z| > |a|$.

### Two rules

| Rule | Time domain | Z domain |
|---|---|---|
| Linearity | $a\,x_1[n] + b\,x_2[n]$ | $a\,X_1(z) + b\,X_2(z)$ |
| Delay | $x[n-k]$ | $z^{-k}\,X(z)$ |

**Derivation: delay rule**

$$\mathcal{Z}\{x[n-k]\} = \sum_{n} x[n-k]\,z^{-n} = \sum_{m} x[m]\,z^{-(m+k)} = z^{-k}X(z)$$

The substitution is $m = n - k$.

### Example 1

| $x[n]$ | $\textcolor{#2a78d6}{2}\,\delta[n]$ | $-\,\delta[n-2]$ | $+\textcolor{#2a78d6}{3}\,\delta[n-5]$ |
| --- | --- | --- | --- |
|  | ↓ $\delta[n] \to 1$ | ↓ $\delta[n-2] \to z^{-2}$ | ↓ $\delta[n-5] \to z^{-5}$ |
| $X(z)$ | $\textcolor{#2a78d6}{2}$ | $-\,z^{-2}$ | $+\textcolor{#2a78d6}{3}\,z^{-5}$ |

$$X(z) = 2 - z^{-2} + 3z^{-5}$$

### Example 2

| $x[n]$ | $(0.5)^n\,u[n]$ | $+\,(-0.3)^n\,u[n]$ |
| --- | --- | --- |
|  | ↓ table, $a = 0.5$ | ↓ table, $a = -0.3$ |
| $X(z)$ | $\dfrac{1}{1 - 0.5\,z^{-1}}$ | $+\,\dfrac{1}{1 + 0.3\,z^{-1}}$ |

$$X(z) = \frac{1}{1 - 0.5\,z^{-1}} + \frac{1}{1 + 0.3\,z^{-1}}$$

## 2. The convolution theorem

### Convolution becomes multiplication

> $$y[n] = x[n] * h[n] \;\longleftrightarrow\; Y(z) = H(z)\,X(z)$$

$H(z)$ is the Z transform of the impulse response $h[n]$. It is called the transfer function.

**Derivation: convolution theorem**

$$\begin{aligned}
Y(z) &= \sum_{n} \Big(\sum_{k} h[k]\,x[n-k]\Big) z^{-n} && \text{convolution}\\
&= \sum_{k} h[k] \sum_{n} x[n-k]\,z^{-n} && \text{swap the sums}\\
&= \sum_{k} h[k]\,z^{-k}\,X(z) && \text{delay rule}\\
&= H(z)\,X(z) && \text{definition of } H(z)
\end{aligned}$$

### Why this is useful

*Diagram:* $x[n]$ -> $h[n]$ -> $y[n] = x[n] * h[n]$ -> $X(z)$ -> $H(z)$ -> $Y(z) = H(z)\,X(z)$

- A convolution needs a sum for every output sample:

$$y[n] = \sum_{k} h[k]\,x[n-k]$$

- In the Z domain it is one multiplication, $Y(z) = H(z)\,X(z)$

### Example 3

> $$x[n] = \delta[n] + 2\delta[n-1] - \delta[n-2]$$

> $$h[n] = \delta[n] + \delta[n-1]$$

$$X(z) = 1 + 2z^{-1} - z^{-2}$$

$$H(z) = 1 + z^{-1}$$

$$\begin{aligned}
Y(z) &= X(z)\,H(z) = (1 + 2z^{-1} - z^{-2})(1 + z^{-1})\\
&= (1 + 2z^{-1} - z^{-2}) + (z^{-1} + 2z^{-2} - z^{-3})
\end{aligned}$$

$$Y(z) = 1 + 3z^{-1} + z^{-2} - z^{-3}$$

### Example 3, continued

| $Y(z)$ | $1$ | $+\textcolor{#2a78d6}{3}\,z^{-1}$ | $+\,z^{-2}$ | $-\,z^{-3}$ |
| --- | --- | --- | --- | --- |
|  | ↓ $1 \to \delta[n]$ | ↓ $z^{-1} \to \delta[n-1]$ | ↓ $z^{-2} \to \delta[n-2]$ | ↓ $z^{-3} \to \delta[n-3]$ |
| $y[n]$ | $\delta[n]$ | $+\textcolor{#2a78d6}{3}\,\delta[n-1]$ | $+\,\delta[n-2]$ | $-\,\delta[n-3]$ |

$$y[n] = \delta[n] + 3\delta[n-1] + \delta[n-2] - \delta[n-3]$$

## 3. The inverse Z transform

### Inspection

We use the table to go back from $X(z)$ to $x[n]$ by comparing the values.

| $x[n]$ | $X(z)$ |
|---|---|
| $\delta[n-k]$ | $z^{-k}$ |
| $a^n u[n]$ | $\dfrac{1}{1 - a z^{-1}}$ |

### Example 1

| $X(z)$ | $\dfrac{1}{1 - 0.5\,z^{-1}}$ |
| --- | --- |
|  | ↓ table, $a = 0.5$ |
| $x[n]$ | $(0.5)^n\,u[n]$ |

### Example 2

$$X(z) = \underbrace{z^{-2}}_{\text{delay by 2}}\;\underbrace{\frac{1}{1 - 0.5\,z^{-1}}}_{\text{table, } a = 0.5}$$

The $z^{-2}$ appears from a delay $n - 2$. From the table, we deduce:

$$x[n] = (0.5)^{n-2}\,u[n-2]$$

### Example 3

| $X(z)$ | $\dfrac{\textcolor{#2a78d6}{3}}{1 - 0.5\,z^{-1}}$ | $+\;\dfrac{\textcolor{#2a78d6}{2}}{1 + 0.25\,z^{-1}}$ |
| --- | --- | --- |
|  | ↓ table, $a = 0.5$ | ↓ table, $a = -0.25$ |
| $x[n]$ | $\textcolor{#2a78d6}{3}\,(0.5)^n\,u[n]$ | $+\;\textcolor{#2a78d6}{2}\,(-0.25)^n\,u[n]$ |

$$x[n] = 3\,(0.5)^n\,u[n] + 2\,(-0.25)^n\,u[n]$$

### Example 4

$$H(z) = \frac{1}{1 - \frac34 z^{-1}}, \qquad x[n] = \left(\tfrac13\right)^n u[n] \;\Rightarrow\; X(z) = \frac{1}{1 - \frac13 z^{-1}}$$

$$Y(z) = H(z)\,X(z) = \frac{1}{\left(1 - \frac34 z^{-1}\right)\left(1 - \frac13 z^{-1}\right)}$$

Let's try to rewrite it as a sum of two terms:

$$Y(z) = \frac{A}{1 - \frac34 z^{-1}} + \frac{B}{1 - \frac13 z^{-1}}$$

### Example 4, continued

To find $A$, multiply both sides by $1 - \frac34 z^{-1}$:

$$\frac{1}{1 - \frac13 z^{-1}} = A + \frac{B\left(1 - \frac34 z^{-1}\right)}{1 - \frac13 z^{-1}}$$

Now set $z^{-1} = \frac43$. The $B$ term vanishes:

$$A = \frac{1}{1 - \frac13 \cdot \frac43} = \frac{1}{1 - \frac49} = \frac95$$

To find $B$, multiply both sides by $1 - \frac13 z^{-1}$:

$$\frac{1}{1 - \frac34 z^{-1}} = \frac{A\left(1 - \frac13 z^{-1}\right)}{1 - \frac34 z^{-1}} + B$$

Now set $z^{-1} = 3$. The $A$ term vanishes:

$$B = \frac{1}{1 - \frac34 \cdot 3} = \frac{1}{1 - \frac94} = -\frac45$$

### Example 4, continued

| $Y(z)$ | $\dfrac{\textcolor{#2a78d6}{9/5}}{1 - \frac34 z^{-1}}$ | $+\;\dfrac{\textcolor{#2a78d6}{-4/5}}{1 - \frac13 z^{-1}}$ |
| --- | --- | --- |
|  | ↓ table, $a = \frac34$ | ↓ table, $a = \frac13$ |
| $y[n]$ | $\textcolor{#2a78d6}{\tfrac95}\left(\tfrac34\right)^n u[n]$ | $\textcolor{#2a78d6}{-\tfrac45}\left(\tfrac13\right)^n u[n]$ |

$$y[n] = \tfrac95\left(\tfrac34\right)^n u[n] - \tfrac45\left(\tfrac13\right)^n u[n]$$

### Example 5

$$H(z) = \frac{1 + z^{-1}}{\left(1 - \frac12 z^{-1}\right)\left(1 + \frac14 z^{-1}\right)}$$

Find $h[n]$. The poles are $\frac12$ and $-\frac14$:

$$H(z) = \frac{A}{1 - \frac12 z^{-1}} + \frac{B}{1 + \frac14 z^{-1}}$$

### Example 5, continued

To find $A$, multiply both sides by $1 - \frac12 z^{-1}$:

$$\frac{1 + z^{-1}}{1 + \frac14 z^{-1}} = A + \frac{B\left(1 - \frac12 z^{-1}\right)}{1 + \frac14 z^{-1}}$$

Now set $z^{-1} = 2$. The $B$ term vanishes:

$$A = \frac{1 + 2}{1 + \frac14 \cdot 2} = \frac{3}{\frac32} = 2$$

To find $B$, multiply both sides by $1 + \frac14 z^{-1}$:

$$\frac{1 + z^{-1}}{1 - \frac12 z^{-1}} = \frac{A\left(1 + \frac14 z^{-1}\right)}{1 - \frac12 z^{-1}} + B$$

Now set $z^{-1} = -4$. The $A$ term vanishes:

$$B = \frac{1 - 4}{1 - \frac12 \cdot (-4)} = \frac{-3}{3} = -1$$

### Example 5, continued

| $H(z)$ | $\dfrac{\textcolor{#2a78d6}{2}}{1 - \frac12 z^{-1}}$ | $+\;\dfrac{\textcolor{#2a78d6}{-1}}{1 + \frac14 z^{-1}}$ |
| --- | --- | --- |
|  | ↓ table, $a = \frac12$ | ↓ table, $a = -\frac14$ |
| $h[n]$ | $\textcolor{#2a78d6}{2}\left(\tfrac12\right)^n u[n]$ | $\textcolor{#2a78d6}{-1}\left(-\tfrac14\right)^n u[n]$ |

$$h[n] = 2\left(\tfrac12\right)^n u[n] - \left(-\tfrac14\right)^n u[n]$$

### Partial fractions: recipe

For $Y(z) = \dfrac{b_0 + b_1 z^{-1}}{(1 - p_1 z^{-1})(1 - p_2 z^{-1})}$ with real $p_1 \neq p_2$:

1. Write $Y(z) = \dfrac{A}{1 - p_1 z^{-1}} + \dfrac{B}{1 - p_2 z^{-1}}$

2. For $A$, multiply $Y(z)$ by $1 - p_1 z^{-1}$ and set $z^{-1} = 1/p_1$. The $B$ term has a zero in front of it and disappears

3. Do the same for $B$ with $z^{-1} = 1/p_2$

4. Invert each term with the table

## 4. Transfer function and difference equations

### From a difference equation to H(z)

$$\sum\nolimits_{k} a_k\,y[n-k] = \sum\nolimits_{m} b_m\,x[n-m]$$

Transform both sides. A delay of $k$ samples is a factor $z^{-k}$, and $Y(z)$, $X(z)$ come out of the sums:

$$\sum\nolimits_{k} a_k\,z^{-k}\,Y(z) = \sum\nolimits_{m} b_m\,z^{-m}\,X(z) \;\Rightarrow\; Y(z)\sum\nolimits_{k} a_k\,z^{-k} = X(z)\sum\nolimits_{m} b_m\,z^{-m}$$

$$H(z) = \frac{Y(z)}{X(z)} = \frac{\sum_{m} b_m z^{-m}}{\sum_{k} a_k z^{-k}}$$

### Example 1

$$y[n] = x[n] + b\,y[n-1]$$

Transform both sides:

$$Y(z) = X(z) + b\,z^{-1}\,Y(z) \quad\Rightarrow\quad (1 - b\,z^{-1})\,Y(z) = X(z)$$

Divide by $X(z)$:

$$H(z) = \frac{1}{1 - b\,z^{-1}}$$

This is the pair $a^n u[n]$ with $a = b$, so $h[n] = b^n u[n]$.

### Example 2

$$H(z) = \frac{1 + z^{-1}}{1 - 0.5\,z^{-1}} = \frac{Y(z)}{X(z)}$$

$$(1 - 0.5\,z^{-1})\,Y(z) = (1 + z^{-1})\,X(z) \quad\Rightarrow\quad Y(z) - 0.5\,z^{-1}Y(z) = X(z) + z^{-1}X(z)$$

Use linearity and the delay rule:

$$\begin{array}{rclcrcl} Y(z) &\longleftrightarrow& y[n] & \qquad & X(z) &\longleftrightarrow& x[n]\\ -0.5\,z^{-1}Y(z) &\longleftrightarrow& -0.5\,y[n-1] & & z^{-1}X(z) &\longleftrightarrow& x[n-1] \end{array}$$

$$y[n] - 0.5\,y[n-1] = x[n] + x[n-1]$$

### Your turn

Find $H(z)$ for

$$y[n] - \tfrac34\,y[n-1] + \tfrac18\,y[n-2] = 2\,x[n-1]$$

**Show the answer**

$$Y(z)\left(1 - \tfrac34 z^{-1} + \tfrac18 z^{-2}\right) = 2z^{-1}X(z) \quad\Rightarrow\quad H(z) = \frac{2z^{-1}}{1 - \frac34 z^{-1} + \frac18 z^{-2}}$$

## 5. Poles and stability

### Poles and zeros

$$H(z) = \frac{1 + z^{-1}}{1 - 0.5\,z^{-1}} = \frac{z + 1}{z - 0.5}$$

- A zero is a value of $z$ where $H(z) = 0$. Here $z = -1$

- A pole is a value of $z$ where the denominator is zero and $H(z)$ blows up. Here $z = 0.5$

- A pole $p$ puts a term $p^n$ in the impulse response

- A causal system is stable when every pole is inside the unit circle, $|p| < 1$

### Stability

### Two poles

## Summary

- The Z transform is $X(z) = \sum_{n} x[n]\,z^{-n}$, and a delay of $k$ samples is a factor $z^{-k}$
- Convolution becomes a product: $Y(z) = H(z)\,X(z)$
- Inspection and partial fractions take $Y(z)$ back to $y[n]$
- A difference equation gives $H(z)$ directly from its coefficients
- A causal system is stable when its poles are inside the unit circle
- On the unit circle, $z = e^{j\omega}$, $H(z)$ is the frequency response: Lecture 3
