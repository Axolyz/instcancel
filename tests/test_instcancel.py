import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from instcancel.engine import Mismatch, align, cancel


class Tests(unittest.TestCase):
    def setUp(self):
        self.rate = 44100
        self.rng = np.random.default_rng(27)
        self.x = self.rng.normal(0, 0.1, (self.rate * 6, 2)).astype("f")

    def test_shift_polarity_gain(self):
        for k in [-730, 0, 2800]:
            y = np.roll(self.x * -1.2, k, axis=0)
            match = align(self.x, y, self.rate)
            self.assertEqual((match.offset, match.polarity), (k, -1))
            out, _ = cancel(self.x, y, self.rate, match)
            self.assertEqual(out.shape, y.shape)
            self.assertLess(out[8192:-8192].std(), 0.001)

    def test_offset_limits(self):
        for length in (2, 6):
            x = self.x[: length * self.rate]
            for k in (-self.rate, -self.rate // 2, 0, self.rate // 2, self.rate):
                y = np.roll(x, k, axis=0)
                if k > 0:
                    y[:k] = 0
                elif k < 0:
                    y[k:] = 0
                with self.subTest(length=length, k=k):
                    if abs(k) == self.rate:
                        match = align(x, y, self.rate, 1000)
                    elif k:
                        match = align(x, y, self.rate)
                    else:
                        match = align(x, y, self.rate, 0)
                    self.assertEqual(match.offset, k)
        with self.assertRaises(Mismatch):
            align(self.x, np.roll(self.x, 10, axis=0), self.rate, 0)

    def test_invalid_limits(self):
        for limit in (-1, 1000.1, float("nan")):
            with self.assertRaises(ValueError):
                align(self.x, self.x, self.rate, limit)
            p = subprocess.run(
                [
                    "instcancel",
                    "a",
                    "b",
                    "--analyze",
                    "--json",
                    "--max-offset-ms",
                    str(limit),
                ],
                capture_output=True,
                check=False,
            )
            self.assertEqual(p.returncode, 2)
            self.assertIn("1000", json.loads(p.stdout)["error"])

    def test_fractional(self):
        f = np.fft.rfftfreq(len(self.x))
        b = np.fft.irfft(
            np.fft.rfft(self.x, axis=0) * np.exp(-2j * np.pi * f[:, None] * 3.34),
            axis=0,
        ).astype("f")
        result = align(self.x, b, self.rate)
        self.assertAlmostEqual(
            result.offset - np.median(result.delays), 3.34, delta=0.04
        )

    def test_keep_voice(self):
        t = np.arange(len(self.x)) / self.rate
        lead = (0.1 * np.sin(2 * np.pi * 350 * t)).astype("f")[:, None]
        a = self.x + lead
        match = align(a, self.x, self.rate)
        out, _ = cancel(a, self.x, self.rate, match)
        self.assertLess((out - lead).std(), 0.02)

    def test_reject(self):
        for b in [
            np.roll(self.x, 22500, axis=0),
            self.x[::-1],
            np.zeros_like(self.x),
            np.vstack([self.x, self.x]),
            np.concatenate([self.x[:120000], self.x[120500:]]),
        ]:
            with self.assertRaises(Mismatch):
                align(self.x, b, self.rate)

    def test_batch_json_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wavfile.write(root / "声 音.wav", self.rate, self.x)
            wavfile.write(root / "ref.wav", self.rate, -self.x)
            job = {
                "mix": "声 音.wav",
                "instrumental": "ref.wav",
                "output": "result.wav",
            }
            manifest = root / "jobs.json"
            manifest.write_text(json.dumps([job, job]))
            p = subprocess.run(
                [
                    "instcancel",
                    "--batch",
                    str(manifest),
                    "--mode",
                    "aggressive",
                    "--json",
                ],
                capture_output=True,
                check=False,
            )
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertEqual(
                [r["status"] for r in json.loads(p.stdout)], ["ok", "error"]
            )
            rate, a = wavfile.read(root / "result.wav")
            self.assertEqual(rate, self.rate)
            self.assertEqual(a.shape, self.x.shape)
            self.assertTrue(np.isfinite(a).all())
