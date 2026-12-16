"""Optional local regression tests. See README.zh-CN.md for official sources."""

import json
import unittest
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft

from instcancel.engine import align, decode

ROOT = Path(__file__).parent
PAIRS = json.loads((ROOT / "maou.json").read_text(encoding="utf-8"))
AVAILABLE = all(
    (ROOT / job[k]).is_file() for job in PAIRS for k in ("mix", "instrumental")
)


@unittest.skipUnless(AVAILABLE, "local/ 下未安装魔王魂测试曲")
class AudioTests(unittest.TestCase):
    def test_alignment_and_subsample_shifts(self):
        for job in PAIRS:
            with self.subTest(track=job["mix"]):
                a, rate = decode(ROOT / job["mix"])
                b, _ = decode(ROOT / job["instrumental"], rate)
                match = align(a, b, rate)
                self.assertEqual(match.offset, 0)
                self.assertGreater(match.coverage, 0.95)
                self.assertTrue(match.anchors)
                if "burning_heart" in job["mix"]:
                    self.assertFalse(any(56 < t < 80 for t in match.weak))
                    continue
                x, y = a[40 * rate : 60 * rate], b[40 * rate : 60 * rate]
                freq = np.fft.rfftfreq(len(y))[:, None]
                for delay in (0.48, 441.34, -120.25):
                    shifted = irfft(
                        rfft(y, axis=0) * np.exp(-2j * np.pi * freq * delay), axis=0
                    ).astype("f")
                    for limit in (25, 500):
                        m = align(x, shifted, rate, limit)
                        error = abs(m.offset - m.delays - delay)
                        self.assertLess(np.median(error), 0.05)
                        self.assertLess(np.percentile(error, 95), 0.15)


TOMOZO = json.loads((ROOT / "tomozo.json").read_text(encoding="utf-8"))


@unittest.skipUnless(
    all((ROOT / j[k]).is_file() for j in TOMOZO for k in ("mix", "instrumental")),
    "local/tomozo/ 下未安装友蔵测试曲",
)
class TomozoTests(unittest.TestCase):
    def test_official_pairs(self):
        from instcancel.engine import Mismatch

        for job in TOMOZO:
            name = Path(job["output"]).stem
            with self.subTest(track=name):
                a, rate = decode(ROOT / job["mix"])
                b, _ = decode(ROOT / job["instrumental"], rate)
                if name in {"akashic", "comet", "lupinus", "answer"}:
                    m = align(a, b, rate)
                    self.assertGreater(m.coverage, 0.95)
                    self.assertEqual(m.offset, 0)
                else:
                    with self.assertRaises(Mismatch):
                        align(a, b, rate)
