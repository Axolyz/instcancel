"""Compare each opt-in correction against standard on known mixtures."""

import json

import numpy as np
from benchmark import RATE, read, rms
from scipy import signal

from instcancel.engine import align, cancel

VARIANTS = {
    "standard": {},
    "multiscale": {"multiscale": True},
    "multiband": {"multiband": True},
    "second": {"second_pass": 1},
    "combined": {"multiscale": True, "multiband": True, "second_pass": 1},
}


def compare(b, v, case):
    active = slice(4 * RATE, -2 * RATE)
    t = np.arange(len(b))[:, None] / RATE
    v = v.copy()
    v[: active.start] = 0
    v[active.stop :] = 0
    v *= rms(b) * 0.8 / rms(v)
    backing = b.copy()
    if case == "fast":
        backing[active] *= 0.80 + 0.18 * np.sin(2 * np.pi * 5 * t[active])
    if case == "bands":
        low = signal.sosfiltfilt(
            signal.butter(4, 340, fs=RATE, output="sos"), b, axis=0
        )
        high = signal.sosfiltfilt(
            signal.butter(4, 2900, "highpass", fs=RATE, output="sos"), b, axis=0
        )
        mid = b - low - high
        backing[active] -= (
            (0.34 + 0.1 * np.sin(t[active] * 8)) * mid[active]
            + 0.1 * low[active]
            + 0.18 * high[active]
        )
    if case == "leak":
        backing[active] *= 1.26
    a = backing + v
    m = align(a, b, RATE)
    target = v[active]
    res = {}
    for name, options in VARIANTS.items():
        out, g = cancel(a, b, RATE, m, **options)
        pred = out[active] / g
        res[name] = {
            "sdr_db": round(float(20 * np.log10(rms(target) / rms(pred - target))), 3),
            "voice_projection": round(
                float(np.sum(pred * target) / np.sum(target**2)), 5
            ),
        }
    return res


if __name__ == "__main__":
    results = []
    for inst, voc in [("hm2", "m96"), ("m95", "r6"), ("r15", "m96")]:
        b, v = read(inst, 12), read(voc, 8)
        for case in ["fast", "bands", "leak", "static"]:
            row = {"backing": inst, "voice": voc, "case": case, **compare(b, v, case)}
            results.append(row)
            print(json.dumps(row), flush=True)
