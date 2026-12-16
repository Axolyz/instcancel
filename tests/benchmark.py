"""Local controlled mixtures with known vocals. Run from the project root."""

import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from instcancel.engine import align, cancel, decode

RATE = 44100
ROOT = Path(__file__).resolve().parents[1] / "local" / "tomozo"


def read(stem, start):
    audio, rate = decode(ROOT / f"{stem}.mp3")
    if rate != RATE:
        raise ValueError(stem)
    return audio[start * rate : (start + 18) * rate].copy()


def rms(x):
    return np.sqrt(np.mean(x * x))


def render(backing, voice, style):
    # A known lead with six vocal-free seconds. These samples are never exported.
    t = np.arange(len(backing))[:, None] / RATE
    v = voice.copy()
    active = slice(4 * RATE, -2 * RATE)
    v[: 4 * RATE] = 0
    v[-2 * RATE :] = 0
    v *= rms(backing) / rms(v) * 0.85
    q = backing.copy()
    if style == "eq":
        q = signal.lfilter([0.83, 0.17], [1], q, axis=0).astype("f")
        q *= np.minimum(1, 0.94 + 0.17 * np.sin(t * 3))
    elif style == "ducking":
        envelope = np.sqrt(
            uniform_filter1d(np.mean((v + q) ** 2, axis=1), 4000).clip(0)
        )
        q *= 1 / (1 + 1.2 * envelope)[:, None]
    elif style == "step":
        q[active] *= 0.6
    mix = v + q
    match = align(mix, backing, RATE)
    target = v[active]
    result = {}
    for name, strength in [("local", 0), ("profile", 1)]:
        info = {}
        out, g = cancel(
            mix, backing, RATE, match, profile_strength=strength, diagnostics=info
        )
        if strength and not info["profile_used"]:
            raise ValueError("No stable profile")
        pred = out[active] / g
        result[name] = {
            "sdr_db": round(float(20 * np.log10(rms(target) / rms(target - pred))), 3),
            "lead_projection": round(
                float(np.sum(target * pred) / np.sum(target**2)), 5
            ),
        }
    return result


if __name__ == "__main__":
    results = []
    for inst, voc in [("hm2", "m96"), ("m95", "r6"), ("r15", "m96")]:
        b, v = read(inst, 12), read(voc, 8)
        for style in ["same", "eq", "ducking", "step"]:
            results.append(
                {
                    "backing": inst,
                    "vocal": voc,
                    "condition": style,
                    **render(b, v, style),
                }
            )
    print(json.dumps(results, indent=2))
