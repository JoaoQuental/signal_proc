FIRST: do a dict: train_samples = {word: tuple(load_clips(word, split="train", quantity=100)) for word in TIER1} lets you look up train_samples["zero"] directly by name instead of remembering index numbers.clips for clips with load_clips method
split= train, quantity=100, FOR ALL IN TIER1 list

THEN: per word: number of different speakers, gender split, duration

THEN: per signal: length of the float32 list, peak emplitude, RMS loudness

THEN: plot 3 time-domain waveforms(3 different clips) for the words: zero, one, eight, plus, point (put the plots side by side for each word, each word should have a row with 3 plots)

THEN: plot the DFT magnitude in dB against frequency in Hz (np.fft.rfft, np.fft.rfftfreq, Hann window, as in Lecture 3 (L3_frquency_response....md)). Do the same 3 different clips for the words: zero, one, eight, plus, point (put the plots side by side for each word, each word should have a row with 3 plots)

THEN: add a audio listening cell using IPython.display.Audio to check for noise, clipping, or mislabeled words, with a dropdown list with all the tier1 words for the user to slect and it gets a random audio from that