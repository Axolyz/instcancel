"""Constrained stereo alignment and adaptive complex subtraction."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal as sig
from scipy.fft import irfft, rfft
from scipy.ndimage import median_filter
from scipy.ndimage import uniform_filter as uf


class Mismatch(ValueError):
    """Inputs need upstream editing."""


def decode(path, rate=None):
    path = str(Path(path).resolve(strict=True))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "csv=p=0",
            path,
        ],
        check=False,
        capture_output=True,
    )
    if not probe.stdout.strip():
        raise ValueError(f"无法读取音频 {path}")
    rate = rate or int(probe.stdout.strip())
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-ar",
            str(rate),
            "-ac",
            "2",
            "-f",
            "f32le",
            "-",
        ],
        check=False,
        capture_output=True,
    )
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace")[:500])
    x = np.frombuffer(proc.stdout, np.float32).reshape(-1, 2)
    if not np.isfinite(x).all() or not len(x):
        raise ValueError("无有效采样")
    return x, rate


@dataclass
class Match:
    offset: int
    polarity: int
    times: np.ndarray
    delays: np.ndarray
    correlation: float
    coverage: float
    weak: list


def fractional(x, y, rate):
    # Cross-spectrum phase slope after the integer shift. Avoid wrapped high bins.
    n = 4096
    freq = np.fft.rfftfreq(n)
    idx = (freq > min(0.12, 5500 / rate)) & (freq < 0.31)
    win = np.hanning(n).astype("f")[:, None]

    def spec(z):
        return rfft(z[: len(z) // n * n].reshape(-1, n, 2) * win, axis=1)[:, idx]

    h = (spec(x) * spec(y).conj()).sum(2)
    weight = abs(h)
    d = -(np.angle(h) * weight).sum(1) / (
        2 * np.pi * (weight * freq[idx]).sum(1) + 1e-12
    )
    if np.std(d) < 0.23 and weight.mean() > 0.0001:
        return float(np.clip(np.median(d), -0.55, 0.55))
    return 0.0


def align(a, b, rate, max_ms=500):
    if not 0 <= max_ms <= 1000:
        raise ValueError("微移上限范围为 0–1000 ms")
    # Positive offset reads later samples of the instrumental.
    limit = round(rate * max_ms / 1000)
    length = min(len(a), len(b))
    if length < rate * 2:
        raise Mismatch("需要至少 2 秒音频")
    if abs(len(a) - len(b)) > max(rate * 5, length * 0.04):
        raise Mismatch("时长差异过大，请先对齐曲目结构")
    window = rate
    radius = limit + round(0.025 * rate)
    rows = []
    for k in range(0, length - window + 1, window):
        x = a[k : k + window]
        if np.mean(x * x) < 1e-9:
            continue
        start, end = k - radius, k + window + radius
        y = b[max(0, start) : end]
        if start < 0 or end > len(b):
            y = np.pad(y, ((max(0, -start), max(0, end - len(b))), (0, 0)))
        c = sum(
            sig.correlate(y[:, j], x[:, j], "valid", method="fft") for j in range(2)
        )
        j = int(np.argmax(abs(c)))
        ref = y[j : j + window]
        r = float(c[j] / (np.linalg.norm(x) * np.linalg.norm(ref) + 1e-10))
        d = fractional(x, ref * np.sign(r), rate) if abs(r) > 0.22 else 0
        rows.append((k / rate + 0.5, j - radius - d, r))
    if not rows:
        raise Mismatch("找不到有效声音")
    ts, lag, corr = np.array(rows).T
    strong = abs(corr) > 0.22
    if not strong.any():
        raise Mismatch("共同信号不足，请检查伴奏版本和时间轴")
    # Ignore edge windows whose centers fall outside the estimated overlap.
    centers = ts * rate + np.median(lag[strong])
    keep = (centers >= 0) & (centers < len(b))
    ts, lag, corr, strong = (v[keep] for v in (ts, lag, corr, strong))
    if strong.sum() < max(1 if length < 4 * rate else 3, len(ts) * 0.55):
        raise Mismatch("共同信号不足，请检查伴奏版本和时间轴")
    polarity = 1 if np.median(corr[strong]) > 0 else -1
    offset = round(np.median(lag[strong]))
    if abs(offset) > limit:
        raise Mismatch(f"整体偏移超过 ±{max_ms} ms，请在上游平移")
    good = (corr * polarity > 0.22) & (abs(lag - offset) <= rate * 0.00045)
    if good.mean() < 0.65 or (strong & ~good).sum() > max(1, 0.035 * len(ts)):
        raise Mismatch("局部偏移或极性不一致，请先检查剪辑点")
    residual = median_filter(
        offset - lag[good], size=min(5, 2 * ((good.sum() - 1) // 2) + 1), mode="nearest"
    )
    jumps = np.flatnonzero(abs(np.diff(residual)) > 1.5 + 0.55 * np.diff(ts[good]))
    if len(jumps):
        raise Mismatch(f"约 {ts[good][jumps[0] + 1]:.2f} 秒处延迟突变，请先处理时间轴")
    # Reject long internal breaks, but allow quiet heads and tails.
    weak_indices = np.flatnonzero(~good)
    for group in np.split(weak_indices, np.where(np.diff(weak_indices) > 1)[0] + 1):
        if len(group) >= 5 and group[0] > 0 and group[-1] < len(ts) - 1:
            raise Mismatch(f"约 {ts[group[0]]:.2f} 秒起持续失配，请检查伴奏结构")
    weak = [round(float(t), 3) for t in ts[~good]]
    return Match(
        offset,
        polarity,
        ts[good],
        residual,
        float(np.median(abs(corr[good]))),
        float(good.mean()),
        weak,
    )


def ms(x):
    return np.stack([x.mean(1), (x[:, 1] - x[:, 0]) * 0.5], 1)


def cancel(a, b, F, match, aggressive=False, progress=None):
    off = match.offset
    ts, ds = match.times, match.delays
    z = np.zeros_like(a)
    m, n = max(0, -off), max(0, off)
    count = min(len(a) - m, len(b) - n)
    z[m : m + count] = b[n : n + count] * match.polarity
    N = 4096
    hop = 512
    w = sig.windows.hann(N, sym=False).astype("f")

    def frames(x):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(x, ((N // 2, N), (0, 0))), N, axis=0
        )[::hop]

    A, B = frames(ms(a)), frames(ms(z))
    o = np.zeros((len(a) + 6144, 2), "f")
    for l in range(0, len(A), 256):
        ix = slice(max(0, l - 24), l + 280)
        j = l - ix.start
        sub = slice(j, j + 256)
        x, y = [rfft(q[ix] * w) for q in (A, B)]
        time = np.arange(ix.start, ix.start + len(x)) * hop / F
        delay = np.interp(time, ts, ds)
        y *= np.exp(-2j * np.pi * delay[:, None, None] * np.fft.rfftfreq(N))

        def smooth(q):
            return uf(q, (19, 1, 15))

        p = abs(y) ** 2
        q = abs(x) ** 2
        cross = smooth(x * y.conj())
        pp = smooth(p) + 1e-8
        coh = abs(cross) / np.sqrt(pp * (smooth(q) + 1e-8))
        prior = cross / pp
        wt = 1 / (p + 4 * abs(x - prior * y) ** 2 + 0.0002)
        robust = smooth(wt * x * y.conj()) / (smooth(wt * p) + 1e-8)
        h = 0.28 * prior + 0.72 * robust
        h *= np.minimum(1, 1.13 / (abs(h) + 1e-8)) * np.clip((coh - 0.1) / 0.32, 0, 1)
        residual = x - y * h
        if aggressive:
            en = uf(abs(residual) ** 2, (3, 1, 3)).clip(0)
            noise = uf(p, (3, 1, 3)).clip(0) * 0.065
            noise[:, 0] += en[:, 1]
            gain = (
                0.10 + 0.90 * uf(en / (en + noise + 1e-9), (3, 1, 3)).clip(0, 1) ** 1.2
            )
            gain[:, 1] *= 0.42
            residual *= gain
        if progress:
            progress(min(1, (l + 256) / len(A)))
        v = irfft(residual[sub]) * w / 3
        for m, row in enumerate(v):
            k = (l + m) * hop
            o[k : k + N] += row.T
    m, s = o[N // 2 : N // 2 + len(a)].T
    out = np.stack([m - s, m + s], 1)
    if not np.isfinite(out).all():
        raise ValueError("输出含异常数值")
    scale = min(0.97 / max(float(abs(out).max()), 1e-12), 1.0)
    return out * scale, scale
