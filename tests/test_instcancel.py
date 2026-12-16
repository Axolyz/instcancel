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
        for k in [-730, 0, 2205]:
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
                        match = align(x, y, self.rate, 500)
                    else:
                        match = align(x, y, self.rate, 0)
                    self.assertEqual(match.offset, k)
        with self.assertRaises(Mismatch):
            align(self.x, np.roll(self.x, 10, axis=0), self.rate, 0)

    def test_coarse_limit_and_options(self):
        y = np.roll(self.x, 2646, axis=0)
        with self.assertRaises(Mismatch):
            align(self.x, y, self.rate)
        self.assertEqual(align(self.x, y, self.rate, 60).offset, 2646)
        for kw in (
            {"local_samples": 0},
            {"local_samples": 21},
            {"anchor_correlation": 0.49},
            {"anchor_correlation": float("nan")},
        ):
            with self.assertRaises(ValueError):
                align(self.x, y, self.rate, **kw)

    def test_vocal_gap_and_half_sample(self):
        # The middle two seconds have a loud centered, unrelated lead.
        r = self.rate
        mix = self.x.copy()
        t = np.arange(2 * r) / r
        mix[2 * r : 4 * r] += (0.42 * np.sin(2 * np.pi * 340 * t))[:, None]
        delay = 441.48
        f = np.fft.rfftfreq(len(mix))
        ref = np.fft.irfft(
            np.fft.rfft(self.x, axis=0) * np.exp(-2j * np.pi * f[:, None] * delay),
            axis=0,
        ).astype("f")
        for limit in [25, 500]:
            m = align(mix, ref, r, limit, anchor_correlation=0.60)
            self.assertEqual(m.anchors, [0.5, 1.5, 4.5, 5.5])
            self.assertTrue(m.pooled)
            self.assertLess(abs(m.offset - m.delays - delay).max(), 0.01)
            out, _ = cancel(mix, ref, r, m)
            self.assertLess((out - (mix - self.x))[r:-r].std(), 0.01)

    def test_missing_reference_and_splice(self):
        r = self.rate
        ref = self.x.copy()
        ref[2 * r : 3 * r] = 0
        m = align(self.x, ref, r)
        self.assertEqual(m.weak, [2.5])
        ref[2 * r : 3 * r] = self.x[2 * r - 20 : 3 * r - 20]
        with self.assertRaises(Mismatch):
            align(self.x, ref, r)
        ref[2 * r : 3 * r] = -self.x[2 * r : 3 * r]
        with self.assertRaises(Mismatch):
            align(self.x, ref, r)

    def test_no_anchors_and_real_drift(self):
        r = self.rate
        ref = self.x.copy()
        for i, shift in enumerate([-2, -1, 0, 0, 1, 2]):
            ref[i * r : (i + 1) * r] = np.roll(
                self.x[i * r : (i + 1) * r], shift, axis=0
            )
        mix = self.x + self.rng.normal(0, 0.10, self.x.shape).astype("f")
        m = align(mix, ref, r)
        self.assertFalse(m.pooled)
        self.assertFalse(m.anchors)
        np.testing.assert_allclose(m.offset - m.delays, [-2, -1, 0, 0, 1, 2], atol=0.05)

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

    def test_learned_response_preserves_center_lead(self):
        # Independent centered signal overlapping both music and a gain change.
        r = self.rate
        mix = self.x.copy()
        active = slice(2 * r, 4 * r)
        lead = self.rng.normal(0, 0.14, (2 * r, 1)).astype("f")
        mix[active] = 0.75 * self.x[active] + lead
        m = align(mix, self.x, r)
        errors = []
        for strength in (0, 0.5, 1):
            info = {}
            out, gain = cancel(
                mix, self.x, r, m, profile_strength=strength, diagnostics=info
            )
            self.assertEqual(info["profile_used"], bool(strength))
            errors.append((out[active] / gain - lead).std())
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[1], errors[0])

    def test_profile_fallback(self):
        m = align(self.x, self.x, self.rate)
        m.anchors = m.anchors[:2]
        info = {}
        out, _ = cancel(self.x, self.x, self.rate, m, diagnostics=info)
        baseline, _ = cancel(self.x, self.x, self.rate, m, profile_strength=0)
        self.assertFalse(info["profile_used"])
        np.testing.assert_array_equal(out, baseline)
        for strength in [-0.1, 1.01, float("nan")]:
            with self.assertRaises(ValueError):
                cancel(self.x, self.x, self.rate, m, profile_strength=strength)

    def test_side_guide_linked_gain(self):
        r = self.rate
        active = slice(2 * r, 4 * r)
        t = np.arange(2 * r) / r
        gain = (0.7 + 0.18 * np.sin(2 * np.pi * 5 * t))[:, None]
        lead = (0.2 * np.sin(2 * np.pi * 415 * t))[:, None]
        mix = self.x.copy()
        mix[active] = self.x[active] * gain + lead
        m = align(mix, self.x, r)
        baseline, _ = cancel(mix, self.x, r, m)
        info = {}
        guided, _ = cancel(mix, self.x, r, m, side_guide=1, diagnostics=info)
        self.assertGreater(info["side_coverage"], 0.15)
        self.assertLess(
            (guided[active] - lead).std(), (baseline[active] - lead).std() * 0.8
        )
        np.testing.assert_allclose(
            np.diff(guided, axis=1), np.diff(baseline, axis=1), atol=1e-6
        )

    def test_side_guide_fallback(self):
        r = self.rate
        for kind in ["mono", "width", "no_profile"]:
            with self.subTest(kind=kind):
                ref = self.x.copy()
                if kind == "mono":
                    ref[:, 1] = ref[:, 0]
                mix = ref.copy()
                active = mix[2 * r : 4 * r]
                if kind == "width":
                    active[:] = 0.6 * active + 0.4 * active.mean(1, keepdims=True)
                else:
                    active *= 0.6
                m = align(mix, ref, r)
                if kind == "no_profile":
                    m.anchors = []
                baseline, _ = cancel(mix, ref, r, m)
                info = {}
                guided, _ = cancel(mix, ref, r, m, side_guide=1, diagnostics=info)
                self.assertEqual(info["side_guided_frames"], 0)
                np.testing.assert_array_equal(baseline, guided)

    def test_side_guide_options(self):
        for opts in [
            ["--side-guide", "1.1"],
            ["--side-guide", "nan"],
            ["--side-guide", "-1"],
            ["--side-guide", "1", "--profile-strength", "0"],
        ]:
            p = subprocess.run(
                ["instcancel", "a", "b", "--json", "--analyze", *opts],
                check=False,
                capture_output=True,
            )
            self.assertEqual(p.returncode, 2)
            self.assertIn("侧声道", json.loads(p.stdout)["error"])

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
