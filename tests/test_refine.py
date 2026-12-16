import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from instcancel import interactive
from instcancel.engine import align, cancel
from instcancel.review import measure
from instcancel.transfer import refine_fit


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.rate = 44100
        self.ref = (
            np.random.default_rng(209).normal(0, 0.066, (7 * self.rate, 2)).astype("f")
        )
        self.t = np.arange(len(self.ref))[:, None] / self.rate
        self.active = slice(self.rate * 3, -self.rate)
        self.lead = np.zeros_like(self.ref)
        self.lead[self.active] = 0.14 * np.sin(self.t[self.active] * 2 * np.pi * 410)

    def errors(self, x, **flags):
        m = align(x, self.ref, self.rate)
        result = []
        for opts in ({}, flags):
            out, g = cancel(x, self.ref, self.rate, m, **opts)
            result.append(np.std((out / g - self.lead)[self.active]))
        return result

    def test_fast_gain(self):
        x = self.ref.copy()
        x[self.active] *= 0.8 + 0.18 * np.sin(self.t[self.active] * 2 * np.pi * 5)
        base, enhanced = self.errors(x + self.lead, multiscale=True)
        self.assertLess(enhanced, base * 0.92)

    def test_frequency_specific_gain(self):
        x = self.ref.copy()
        x[self.active] = 0.78 * x[self.active] + 0.16 * np.roll(
            x[self.active], 1, axis=0
        )
        base, enhanced = self.errors(x + self.lead, multiband=True)
        self.assertLess(enhanced, base)

    def test_fit_update_bound_and_veto(self):
        y = np.ones((90, 2, 40), "F")
        coh = np.ones_like(y.real)
        for v in (0.03, 0.12, 0.75):
            h = refine_fit(np.zeros_like(y), y * v, y, coh, 1)
            z = y * v - h * y
            self.assertTrue(np.allclose(z[:11], v))
            self.assertTrue(np.allclose(z[-11:], v))
            self.assertGreater(float(z.real.min()), v - min(v / 2, 0.12) - 1e-6)
            self.assertLess(float(z.real.min()), v)
        residual = y * 0.2
        residual[:45] *= -1
        after = residual - y * refine_fit(np.zeros_like(y), residual, y, coh, 1)
        np.testing.assert_array_equal(after[44:46], residual[44:46])
        np.testing.assert_array_equal(
            refine_fit(np.zeros_like(y), residual, y, coh, 0), np.zeros_like(y)
        )

    def test_report_detects_leak_and_lead_damage(self):
        m = align(self.ref, self.ref, self.rate)
        data, _ = measure(
            [
                self.ref + self.lead,
                self.ref,
                self.lead + 0.3 * self.ref,
                0.8 * self.lead,
            ],
            self.rate,
            m,
            self.lead,
        )
        self.assertGreater(data["a"]["onset_db"], data["b"]["onset_db"])
        self.assertAlmostEqual(data["b"]["lead_projection"], 0.8, places=4)
        self.assertGreater(data["b"]["lead_sdr_db"], data["a"]["lead_sdr_db"])
        self.assertGreater(data["b"]["clean_depth_db"], data["a"]["clean_depth_db"])

    def test_cli_review_and_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, x in [
                ("mix", self.ref + self.lead),
                ("ref", self.ref),
                ("voice", self.lead),
            ]:
                wavfile.write(root / (name + ".wav"), self.rate, x)
            cmd = [
                "instcancel",
                "mix.wav",
                "ref.wav",
                "-o",
                "out.wav",
                "--review",
                "--multiscale",
                "--multiband",
                "--second-pass",
                "0.7",
                "--lead-reference",
                "voice.wav",
                "--json",
            ]

            def run():
                return subprocess.run(
                    cmd, cwd=root, check=False, capture_output=True, encoding="utf-8"
                )

            result = run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            info = json.loads(result.stdout)
            self.assertTrue(info["multiband_used"])
            self.assertEqual(info["baseline"], "standard")
            folder = root / "out.review"
            self.assertNotIn(
                "__DATA__", (folder / "index.html").read_text(encoding="utf-8")
            )
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["seconds"]), 7)
            self.assertEqual(len(report["clips"]), 1)
            self.assertTrue(np.isfinite(report["b"]["lead_sdr_db"]))
            rate, ab = wavfile.read(folder / "1-ab.wav")
            self.assertEqual(len(ab), 2 * len(self.ref) + rate // 2)
            (root / "out.wav").unlink()
            self.assertEqual(run().returncode, 1)
            self.assertFalse((root / "out.wav").exists())
            self.assertTrue((folder / "index.html").exists())

    def test_gum_custom(self):
        answers = [
            "a.wav",
            "b.wav",
            "custom",
            "50",
            "review\nmultiband\nrefinement",
            "out.wav",
        ]
        with (
            patch("instcancel.shutil.which", return_value="gum"),
            patch(
                "instcancel.subprocess.run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, stdout=s) for s in answers
                ],
            ),
        ):
            args = interactive()
        self.assertIn("--review", args)
        self.assertIn("--multiband", args)
        self.assertNotIn("--multiscale", args)
        self.assertEqual(args[args.index("--refinement") + 1], "1")

    def test_invalid_combinations(self):
        for flags in [
            ["--second-pass", "nan"],
            ["--second-pass", "1.1"],
            ["--review", "--analyze"],
            ["--lead-reference", "a.wav"],
            ["--multiband", "--profile-strength", "0"],
        ]:
            proc = subprocess.run(
                ["instcancel", "a", "b", "--json", *flags],
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(json.loads(proc.stdout)["status"], "error")
