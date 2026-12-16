"""Versioned, editable fits for one pair of decoded audio streams."""

import json
from dataclasses import asdict, dataclass, field
from hashlib import sha256

import numpy as np

from .engine import Match
from .transfer import FFT_SIZE, HOP, band_starts

FORMAT = "instcancel.fit/1"


def source(a, b, rate):
    return {
        "rate": rate,
        "fft_size": FFT_SIZE,
        "hop": HOP,
        "mix_sha256": sha256(a).hexdigest(),
        "instrumental_sha256": sha256(b).hexdigest(),
    }


def read_settings(doc):
    if (
        not isinstance(doc, dict)
        or doc.get("format") != FORMAT
        or not isinstance(doc.get("settings"), dict)
    ):
        raise ValueError("无法识别拟合文件格式")
    return doc["settings"]


def array(value, shape, low, high, dtype="f"):
    x = np.asarray(value)
    if x.dtype.kind not in "fiu":
        raise ValueError("拟合曲线必须是数值数组")
    x = x.astype(dtype, copy=False)
    if (
        x.shape != shape
        or not np.isfinite(x).all()
        or np.any(x < low)
        or np.any(x > high)
    ):
        raise ValueError("拟合数据维度、值或范围错误")
    return x


@dataclass
class Fit:
    replay: bool = False
    profile: tuple | None = None
    reference_gain: float = 1.0
    envelopes: dict = field(default_factory=dict)

    def curve(self, key, values, start, region, total):
        if self.replay:
            return self.envelopes[key][start : start + len(values)]
        if key not in self.envelopes:
            self.envelopes[key] = np.empty(
                (total, *values.shape[1:]), dtype=values.dtype
            )
        # Do not record the context overlapping the next block.
        i = start + region.start
        self.envelopes[key][i : i + len(values[region])] = values[region]
        return values

    def encode(self, a, b, rate, match, settings):
        profile = None
        if self.profile is not None:
            curve, trust, count = self.profile
            profile = {
                "real": curve.real,
                "imag": curve.imag,
                "trust": trust,
                "windows": count,
                "reference_gain": self.reference_gain,
            }
        doc = {
            "format": FORMAT,
            "settings": settings,
            "source": source(a, b, rate),
            "alignment": asdict(match),
            "profile": profile,
            "envelopes": self.envelopes,
        }
        return json.dumps(
            doc, allow_nan=False, default=lambda v: v.tolist(), indent=1
        ).encode()

    @classmethod
    def load(cls, doc, a, b, rate):
        settings = read_settings(doc)
        if doc.get("source") != source(a, b, rate):
            raise ValueError("拟合文件与解码后的输入不匹配")
        try:
            m = Match(**doc["alignment"])
            if (
                type(m.offset) is not int
                or abs(m.offset) > round(rate * settings["max_offset_ms"] / 1000)
                or type(m.polarity) is not int
                or m.polarity not in (-1, 1)
                or type(m.pooled) is not bool
            ):
                raise ValueError("偏移或极性异常")
            length = len(m.times)
            if not length or length > len(a) // rate:
                raise ValueError("无有效对齐窗口")
            m.times = array(m.times, (length,), 0, len(a) / rate, "d")
            radius = settings["local_samples"]
            m.delays = array(m.delays, (length,), -radius, radius, "d")
            if np.any(np.diff(m.times) <= 0):
                raise ValueError("对齐时间必须递增")
            for seq in (m.anchors, m.weak):
                array(seq, (len(seq),), 0, len(a) / rate, "d")
            array([m.coverage, m.correlation], (2,), 0, 1.001)
            fit = cls(replay=True)
            profile = doc["profile"]
            env = doc["envelopes"]
            if not isinstance(env, dict):
                raise TypeError("增益曲线必须为对象")
            if profile is not None:
                shape = (2, FFT_SIZE // 2 + 1)
                h = array(profile["real"], shape, -2, 2) + 1j * array(
                    profile["imag"], shape, -2, 2
                )
                trust = array(profile["trust"], shape, 0, 1)
                count = profile["windows"]
                if (
                    type(count) is not int
                    or not 3 <= count <= 48
                    or not settings["profile_strength"]
                ):
                    raise ValueError("参考频响与设置不一致")
                gain = profile.get("reference_gain", 1.0)
                if type(gain) not in (int, float) or not 0.25 <= gain <= 4:
                    raise ValueError("伴奏基础增益超出 0.25–4")
                fit.reference_gain = gain
                fit.profile = (h, trust, count)
                frames = (len(a) + FFT_SIZE // 2) // HOP + 1
                fit.envelopes["broadband"] = array(
                    env["broadband"], (frames,), 0.49, 1.51
                )
                if settings["multiband"]:
                    fit.envelopes["band_ratio"] = array(
                        env["band_ratio"], (frames, len(band_starts(rate))), 0.29, 2.81
                    )
                    implied = (
                        fit.envelopes["band_ratio"]
                        * fit.envelopes["broadband"][:, None]
                    )
                    if np.any(implied < 0.44999) or np.any(implied > 1.40001):
                        raise ValueError("分频增益超出 0.45–1.4")
            if set(env) != set(fit.envelopes):
                raise ValueError("增益曲线与设置不一致")
            return fit, m
        except (KeyError, TypeError, OverflowError, ValueError) as exc:
            raise ValueError(f"拟合文件数据无效 {exc}") from exc
