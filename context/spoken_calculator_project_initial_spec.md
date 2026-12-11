# Word Recognition with Signal Processing, with a simple application to implement the final classification algorithm: a spoken calculator

## Dataset
We combine two public, labelled audio datasets of one-second, 16 kHz spoken-word clips:
- **Digits and Operators:** MLCommons Multilingual Spoken Words Corpus, English subset: https://mlcommons.org/datasets/multilingual-spoken-words/

**Tier 1 words:** zero, one, two, three, four, five, six, seven, eight, nine, point, negative, plus, minus, times, divide, power, clear, undo (optionally, as complement: divided, “by”, “to”, “the”, “of”, “oh” for zero)

**Tier 2 words:** ten, eleven to nineteen, twenty, thirty, forty, fifty, sixty, seventy, eighty, ninety, hundred, thousand, million, billion, “and”, “a”

**LIST:** zero, one, two, three, four, five, six, seven, eight, nine, point, negative, plus, minus, times, divide, power, clear, undo, divided, by, to, the, of, oh, ten, eleven, twelve, thirteen, fourteen, fifteen, sixteen, seventeen, eighteen, nineteen, twenty, thirty, forty, fifty, sixty, seventy, eighty, ninety, hundred, thousand, million, billion, and, a

> **IMPORTANT:** We will first focus on implementing Tier 1. Tier 2 (also available on the dataset) will only be considered afterwards, if there is time left and it does not prove overly complex.

## Application
The goal is a spoken calculator. The user says an expression with a short pause between words, for example “seven... plus... three” (or another approach, would be to cut the silences and analyse patterns sequentially), and the system returns the written expression and its result. The pipeline is: recording, splitting into words using short-time energy and silence detection (or just pattern identification), filtering, feature extraction, word classification, and finally a small parser that evaluates the expression. To test the full pipeline we build/record test recordings, to then analyse and classify. The calculator logic is deliberately simple. The focus of the project is the signal processing behind the recognition, and the application only gives the project a sense of purpose.

## Signal processing approach
Each recording is preprocessed and split into words by silence detection. For each word, we extract time-domain and frequency-domain features. A simple classification algorithm (e.g. a random forest) then labels each word.

## Research questions
1. How do preprocessing and spectral choices (window type, window length, etc.) affect word recognition accuracy?
2. We test each choice individually and measure the resulting error rate on a held-out test set.
3. Which features work best on spoken words recognition: time-domain or frequency-domain?
4. We test each feature set individually and measure the resulting error rate on a held-out test set.
5. Where does the system fail, and why?
6. We analyse the test results to explain the errors.