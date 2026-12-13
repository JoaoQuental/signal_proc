import unittest
from io import BytesIO

import numpy as np
from scipy.io import wavfile

from src.audio import decode_wav, segment_audio


class AudioInputTest(unittest.TestCase):
    def test_decodes_stereo_audio_and_resamples_to_target_rate(self):
        source_rate = 44100
        samples = np.zeros((source_rate, 2), dtype=np.int16)
        samples[1000:2000, :] = 16000
        buffer = BytesIO()
        wavfile.write(buffer, source_rate, samples)

        decoded = decode_wav(buffer.getvalue())

        self.assertEqual(decoded.dtype, np.float32)
        self.assertEqual(decoded.shape, (16000,))
        self.assertGreater(float(decoded.max()), 0.45)
        self.assertLess(float(decoded.max()), 0.55)

    def test_rejects_empty_or_invalid_wav(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            decode_wav(b"")
        with self.assertRaises(ValueError):
            decode_wav(b"not a wav file")

    def test_segments_merge_short_pauses_and_split_long_pauses(self):
        sample_rate = 16000
        tone = 0.5 * np.sin(
            2 * np.pi * 440 * np.arange(4000) / sample_rate
        ).astype(np.float32)
        silence = np.zeros(sample_rate // 4, dtype=np.float32)
        short_pause = np.zeros(sample_rate // 8, dtype=np.float32)
        long_pause = np.zeros(sample_rate // 2, dtype=np.float32)
        signal = np.concatenate((silence, tone, short_pause, tone, long_pause, tone))

        segments = segment_audio(signal, sample_rate=sample_rate)

        self.assertEqual(len(segments), 2)
        self.assertGreater(segments[0].end_sample, segments[0].start_sample)
        self.assertLess(segments[0].end_sample, segments[1].start_sample)

    def test_silence_has_no_detected_segments(self):
        self.assertEqual(segment_audio(np.zeros(16000, dtype=np.float32)), [])


if __name__ == "__main__":
    unittest.main()
