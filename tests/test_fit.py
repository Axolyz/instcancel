import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from instcancel.transfer import combine


class FitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        r = 44100
        b = np.random.default_rng(219).normal(0, 0.08, (6 * r, 2)).astype("f")
        x = b.copy()
        x[2 * r : 4 * r] += (0.16 * np.sin(np.arange(2 * r) * 0.11))[:, None]
        wavfile.write(self.root / "mix.wav", r, x)
        wavfile.write(self.root / "ref.wav", r, b)
        (self.root / "trial.toml").write_text(
            "multiscale = true\nmultiband = true\nrefinement = 0.6\nside_guide = 0.8\n"
        )

    def invoke(self, out, *args, code=0):
        p = subprocess.run(
            ["instcancel", "mix.wav", "ref.wav", "-o", out, "--json", *args],
            cwd=self.root,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p.returncode, code, p.stdout + p.stderr)
        return json.loads(p.stdout)

    def test_replay_edit_and_verify_source(self):
        self.invoke("first.wav", "--config", "trial.toml", "--save-fit", "fit.json")
        info = self.invoke("replay.wav", "--load-fit", "fit.json")
        self.assertTrue(info["multiband_used"])
        self.assertEqual(info["refinement"], 0.6)
        first = (self.root / "first.wav").read_bytes()
        self.assertEqual(first, (self.root / "replay.wav").read_bytes())
        post = self.invoke("post.wav", "--load-fit", "fit.json", "--mode", "aggressive")
        self.assertEqual(post["mode"], "aggressive")
        self.assertNotEqual(first, (self.root / "post.wav").read_bytes())
        f = self.root / "fit.json"
        doc = json.loads(f.read_text(encoding="utf-8"))
        doc["envelopes"]["broadband"] = [0.86] * len(doc["envelopes"]["broadband"])
        f.write_text(json.dumps(doc))
        self.invoke("changed.wav", "--load-fit", "fit.json")
        self.assertNotEqual(first, (self.root / "changed.wav").read_bytes())
        doc["envelopes"]["band_ratio"].pop()
        f.write_text(json.dumps(doc))
        self.invoke("bad.wav", "--load-fit", "fit.json", code=1)
        (self.root / "mix.wav").write_bytes((self.root / "ref.wav").read_bytes())
        error = self.invoke("bad.wav", "--load-fit", "fit.json", code=1)
        self.assertIn("不匹配", error["error"])
        self.assertFalse((self.root / "bad.wav").exists())

    def test_no_overwrite_and_config_precedence(self):
        info = self.invoke(
            "out.wav",
            "--config",
            "trial.toml",
            "--no-multiband",
            "--second-pass",
            "0.4",
            "--save-fit",
            "fit.json",
        )
        self.assertEqual(info["refinement"], 0.4)
        self.assertFalse(info["multiband"])
        self.invoke("conflict.wav", "--save-fit", "fit.json", code=1)
        self.assertFalse((self.root / "conflict.wav").exists())
        self.invoke("bad.wav", "--load-fit", "fit.json", "--multiband", code=2)
        for s in ["multiband=1", "gain=0.2", "refinement=nan", 'mode="unrecognised"']:
            (self.root / "trial.toml").write_text(s)
            self.invoke("bad.wav", "--config", "trial.toml", code=2)

    def test_local_only_snapshot(self):
        self.invoke("a.wav", "--profile-strength", "0", "--save-fit", "local.json")
        self.invoke("b.wav", "--load-fit", "local.json")
        self.assertEqual(
            (self.root / "a.wav").read_bytes(), (self.root / "b.wav").read_bytes()
        )

    def test_reference_calibration_and_replay(self):
        # Reuse the same fixture with a quieter reference.
        path = self.root / "ref.wav"
        rate, ref = wavfile.read(path)
        wavfile.write(path, rate, ref / 2)
        info = self.invoke("a.wav", "--save-fit", "cal.json")
        self.assertAlmostEqual(info["reference_gain"], 2, places=4)
        self.invoke("b.wav", "--load-fit", "cal.json")
        self.assertEqual(
            (self.root / "a.wav").read_bytes(), (self.root / "b.wav").read_bytes()
        )
        _, out = wavfile.read(self.root / "a.wav")
        _, mix = wavfile.read(self.root / "mix.wav")
        self.assertLess(np.std(out - (mix - ref)), 0.005)
        doc = json.loads((self.root / "cal.json").read_text(encoding="utf-8"))
        doc["profile"]["reference_gain"] = 10
        (self.root / "bad.json").write_text(json.dumps(doc))
        self.invoke("c.wav", "--load-fit", "bad.json", code=1)

    def test_gain_requires_agreement(self):
        from instcancel.transfer import reference_gain

        scores = np.ones(4)
        for gains in [[1.01] * 4, [1.5, 1.5, 1, 1], [5] * 4]:
            self.assertEqual(reference_gain(gains, scores), 1)
        self.assertEqual(reference_gain([2] * 4, scores * 0.92), 1)
        self.assertEqual(reference_gain([0.5] * 3 + [1], scores), 0.5)

    def test_observation_budget(self):
        local = np.full((2, 2, 4), 0.4 + 0.2j)
        profile = np.full((2, 4), 0.92 + 0.05j)
        base = np.array([0.9, 0.7])
        weight = np.full_like(local.real, 0.3)
        band = np.full((2, 1, 4), 0.6)
        side = np.array([0.8, 0.9])
        for q in (0.0, 0.35, 1.0):
            for s in (0.0, 0.65, 1.0):
                got = combine(
                    local,
                    profile,
                    base,
                    weight.copy(),
                    (band, np.full_like(weight, q)),
                    (side, np.full_like(weight[:, 0], s), np.ones(2)),
                )
                ref = 0.7 * local + 0.3 * profile * base[:, None, None]
                ref = (1 - q) * ref + q * profile * band
                ref[:, 0] = (1 - s) * ref[:, 0] + s * profile[0] * side[:, None]
                np.testing.assert_allclose(got, ref)
