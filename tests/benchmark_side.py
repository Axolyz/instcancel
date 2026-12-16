"""Compare optional Side guidance with the default, using real stem excerpts."""

import json

import numpy as np
from benchmark import RATE, read, rms
from scipy.ndimage import uniform_filter1d

from instcancel.engine import align, cancel


def compare(b, v, style):
    r = RATE
    lead = np.repeat(v.mean(axis=1, keepdims=True), 2, axis=1)
    lead[: 4 * r] = 0
    lead[-2 * r :] = 0
    lead *= rms(b) / rms(lead) * 0.85
    active = slice(4 * r, -2 * r)
    if style == "panned":
        lead[:, 1] *= 0.35
    if style == "harmony":
        lead[:, 1] += 0.65 * np.roll(lead[:, 0], int(0.075 * r))
    # linked gain driven by the voice, including a few fast transitions
    env = np.sqrt(uniform_filter1d(lead[:, 0] ** 2, int(0.045 * r)).clip(0))
    gain = (1 / (1 + 0.55 * env / rms(lead))).clip(0.45, 1)[:, None]
    if style == "static":
        gain[:] = 1
    if style == "slow":
        gain = uniform_filter1d(gain, int(0.3 * r), axis=0)
    if style == "narrow":
        b = b.mean(axis=1, keepdims=True) + 0.01 * b
    if style == "side_only":
        m = b.mean(axis=1, keepdims=True)
        backing = m + (b - m) * gain
    elif style == "unlinked":
        gain = np.hstack((gain, np.ones_like(gain)))
        backing = b * gain
    else:
        backing = b * gain
    target = lead * gain
    mix = backing + target
    m = align(mix, b, r)
    result = {}
    for strength in (0, 1):
        info = {}
        out, g = cancel(mix, b, r, m, side_guide=strength, diagnostics=info)
        result[strength] = round(
            float(20 * np.log10(rms(target[active]) / rms((out / g - target)[active]))),
            3,
        )
    return {
        "standard_db": result[0],
        "guided_db": result[1],
        "difference_db": round(result[1] - result[0], 3),
        "side_coverage": info["side_coverage"],
    }


if __name__ == "__main__":
    cases = []
    for inst, voc in [("hm2", "m96"), ("m95", "r6"), ("r15", "m96")]:
        b, v = read(inst, 12), read(voc, 8)
        for style in [
            "linked",
            "slow",
            "static",
            "panned",
            "harmony",
            "side_only",
            "unlinked",
            "narrow",
        ]:
            cases.append(
                {
                    "backing": inst,
                    "voice": voc,
                    "condition": style,
                    **compare(b, v, style),
                }
            )
    print(json.dumps(cases, indent=2))
