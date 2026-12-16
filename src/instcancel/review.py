"""Independent output measurements and an offline A/B listening package."""

import base64
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.io.wavfile import write

EDGES = (0, 130, 350, 900, 2300, 6000, 12000)
LABELS = ("mix", "instrumental", "a", "b")


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def ratio(a, b):
    return round(float(db(a) - db(b)), 3)


def aligned_reference(b, match, length):
    z = np.zeros((length, 2), "f")
    i = max(0, -match.offset)
    j = max(0, match.offset)
    n = min(length - i, len(b) - j)
    z[i : i + n] = b[j : j + n] * match.polarity
    return z


def metrics(x, y, out, bands, onsets):
    # Estimate the predictable component on disjoint FFT frames. Subtract
    # the expected chance correlation of independent complex coefficients.
    def projected(a, b):
        p = (abs(a) ** 2).sum(0)
        q = (abs(b) ** 2).sum(0)
        coherent = abs((a * b.conj()).sum(0)) ** 2 / (q + 1e-12)
        return ((coherent - p / len(a)) / (1 - 1 / len(a))).clip(0)

    def energy(z):
        return float(np.sum(abs(z) ** 2))

    common = projected(out, y)
    ref = energy(y)
    trans = projected(out[onsets], y[onsets])

    def unrelated(z):
        return max(energy(z) - float(projected(z, y).sum()), 1e-12)

    return {
        "depth_db": ratio(energy(x), energy(out)),
        "related_db": ratio(common.sum(), ref),
        "onset_db": ratio(trans.sum(), energy(y[onsets])),
        "other_change_db": ratio(unrelated(out), unrelated(x)),
        "removed_gain_db": ratio(energy(x - out), ref),
        "bands_db": [
            ratio(common[:, s].sum(), energy(y[:, :, s]))
            if energy(y[:, :, s]) > ref * 1e-6
            else None
            for s in bands
        ],
    }


def median(values):
    valid = [x for x in values if x is not None]
    return round(float(np.median(valid)), 3) if valid else None


def measure(tracks, rate, match, lead):
    n = 1024
    freqs = np.fft.rfftfreq(n, 1 / rate)
    starts = np.unique(np.searchsorted(freqs, EDGES))
    starts = starts[starts < len(freqs) - 1]
    bands = [slice(i, j) for i, j in zip(starts, [*starts[1:], len(freqs)])]
    window = np.hanning(n).astype("f")
    points = np.unique(np.rint(np.geomspace(1, len(freqs), 112)).astype(int) - 1)
    peaks = [[] for _ in tracks]
    rows = []
    anchors = set(match.anchors)
    weak = set(match.weak)
    length = len(tracks[0])
    for k in range(0, length, rate):
        # Measure independent, non-overlapping frames after rendering.
        size = min(rate, length - k)
        blocks = max(6, size // n)
        spectra = []
        for j, t in enumerate(tracks):
            samples = t[k : k + blocks * n]
            if len(samples) < blocks * n:
                samples = np.pad(samples, ((0, blocks * n - len(samples)), (0, 0)))
            f = rfft(samples.reshape(blocks, n, 2).transpose(0, 2, 1) * window, axis=2)
            spectra.append(f)
            energy = np.sum(abs(f) ** 2, axis=1) / window.sum() ** 2
            image = np.maximum.reduceat(energy, points, axis=1)
            peaks[j].append(
                np.array([chunk.max(0) for chunk in np.array_split(image, 6)])
            )
        x, y, a, b = spectra
        t = k / rate + 0.5
        delay = np.interp(t, match.times, match.delays)
        y *= np.exp(-2j * np.pi * delay * freqs / rate)
        flux = np.maximum(np.diff(abs(y), axis=0), 0).sum((1, 2))
        onsets = np.argsort(flux)[-max(4, blocks // 5) :] + 1
        row = {
            "start": k // rate,
            "offset_samples": round(float(match.offset - delay), 5),
            "region": "anchor" if t in anchors else "weak" if t in weak else "other",
            "ref_db": round(float(db(np.mean(tracks[1][k : k + size] ** 2))), 3),
        }
        row["similarity"] = round(
            float(
                (x * y.conj()).real.sum()
                / np.sqrt((abs(x) ** 2).sum() * (abs(y) ** 2).sum() + 1e-12)
            ),
            5,
        )
        for label, z in (("a", a), ("b", b)):
            row[label] = metrics(x, y, z, bands, onsets)
        if row["region"] == "anchor":
            row["response_db"] = [
                ratio(np.sum(abs(x[:, :, s]) ** 2), np.sum(abs(y[:, :, s]) ** 2))
                if np.sum(abs(y[:, :, s]) ** 2) > 1e-4
                else None
                for s in bands
            ]
        rows.append(row)
    floor = max(-70, max(r["ref_db"] for r in rows) - 38)
    active = [
        r for r in rows if r["ref_db"] >= floor and r["start"] + 0.5 <= length / rate
    ]

    def summary(label, track):
        anchors = [r[label] for r in active if r["region"] == "anchor"]
        others = [r[label] for r in active if r["region"] == "other"]
        result = {
            "clean_depth_db": median(
                r[label]["depth_db"]
                for r in active
                if r["region"] == "anchor" and r["similarity"] >= 0.97
            ),
            "anchor_depth_db": median(v["depth_db"] for v in anchors),
            "other_related_db": median(v["related_db"] for v in others),
            "other_change_db": median(v["other_change_db"] for v in others),
            "onset_db": median(r[label]["onset_db"] for r in active),
            "band_related_db": [
                median(r[label]["bands_db"][i] for r in active)
                for i in range(len(bands))
            ],
        }
        if lead is not None:
            result["lead_sdr_db"] = ratio(
                np.mean(lead**2), np.mean((lead - track) ** 2)
            )
            result["lead_projection"] = round(
                float(np.sum(lead * track) / np.sum(lead**2)), 5
            )
        return result

    # Approximate stability of the gain curve using dispersion across anchors.
    stable = [r for r in active if r["region"] == "anchor"]
    response = []
    for index in range(len(bands)):
        levels = [
            r["response_db"][index]
            for r in stable
            if r["response_db"][index] is not None
        ]
        response.append(
            round(float(np.subtract(*np.percentile(levels, [75, 25]))), 3)
            if len(levels) >= 3
            else None
        )

    def rank(r):
        v = r["b"]
        # Prioritize audible coherent energy over ratios from quiet tails.
        return r["ref_db"] + max(v["related_db"], v["onset_db"] - 3)

    clips = []
    span = min(8.0, length / rate)
    for r in sorted(active, key=rank, reverse=True):
        start = max(0, min(length / rate - span, r["start"] + 0.5 - span / 2))
        if all(abs(start - c["start"]) >= span - 1e-5 for c in clips):
            clips.append(
                {
                    "start": round(start, 4),
                    "end": round(start + span, 4),
                    "peak": r["start"],
                    "rank": len(clips) + 1,
                }
            )
            if len(clips) == 5:
                break
    if not clips:
        clips = [{"start": 0, "end": span, "peak": 0, "rank": 1}]
    images = []
    for part in peaks:
        pixels = np.clip((db(np.concatenate(part)) + 90) * 255 / 90, 0, 255).astype(
            "uint8"
        )
        images.append(base64.b64encode(pixels.tobytes()).decode())
    data = {
        "duration": length / rate,
        "clean_seconds": [r["start"] for r in stable if r["similarity"] >= 0.97],
        "bands_hz": [*[round(freqs[i]) for i in starts], rate / 2],
        "anchor_gain_iqr_db": response,
        "a": summary("a", tracks[2]),
        "b": summary("b", tracks[3]),
        "seconds": rows,
        "clips": clips,
    }
    return data, {"images": images, "hz": freqs[points].tolist()}


def review(folder, mix, b, rate, match, a, out, info, lead=None):
    tracks = [mix, aligned_reference(b, match, len(mix)), a, out]
    data, images = measure(tracks, rate, match, lead)
    data["settings"] = info.copy()
    for clip in data["clips"]:
        section = slice(round(clip["start"] * rate), round(clip["end"] * rate))
        parts = [track[section] for track in tracks]
        # A single safety gain across all sources and both versions.
        scale = min(1.0, 0.96 / max(1e-9, max(float(abs(s).max()) for s in parts)))
        parts.append(
            np.concatenate((parts[2], np.zeros((rate // 2, 2), "f"), parts[3]))
        )
        for label, s in zip((*LABELS, "ab"), parts, strict=True):
            write(
                folder / f"{clip['rank']}-{label}.wav",
                rate,
                np.rint(s * (scale * 32767)).astype("<i2"),
            )
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    (folder / "report.json").write_text(payload, encoding="utf8")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    page = template.replace("__IMAGES__", json.dumps(images)).replace(
        "__DATA__", payload.replace("<", "\\u003c")
    )
    (folder / "index.html").write_text(page, encoding="utf8")
    return {k: data[k] for k in ("a", "b", "clips")}
