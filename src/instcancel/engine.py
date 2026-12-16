"""Constrained stereo alignment and adaptive complex subtraction."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal as sig
from scipy.fft import irfft, rfft
from scipy.ndimage import median_filter

from . import transfer
from .enhance import suppress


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
    anchors: list
    pooled: bool


def fine_delay(x, y, radius):
    """Estimate lag of y using broadband phase agreement across short frames."""
    n = 4096 if len(x) >= 3 * 4096 else 1024
    if len(x) < 3 * n:
        return 0.0, 0.0
    win = np.hanning(n).astype("f")[None, :, None]

    def spectrum(z):
        return rfft(z[: len(z) // n * n].reshape(-1, n, 2) * win, axis=1)

    X, Y = spectrum(x), spectrum(y)
    power = np.sqrt((abs(X) ** 2).sum(0) * (abs(Y) ** 2).sum(0))
    cross = (X * Y.conj()).sum(0) / (power + 1e-6 * power.mean() + 1e-10)
    # Coherence weighting suppresses vocal-dominated bins and codec noise.
    z = (cross * abs(cross) ** 2).sum(1)
    freq = np.fft.rfftfreq(n)
    z[freq > 0.35] = 0
    # Oversample before fitting the peak, including near half-sample delays.
    factor = 4
    peaks = irfft(z, n=n * factor) * factor
    j = int(np.argmax(abs(peaks)))
    j = j if j < len(peaks) // 2 else j - len(peaks)
    # A stronger competing peak invalidates the window.
    if abs(j) > radius * factor or peaks[j] <= 0:
        return -j / factor, 0.0
    left, center, right = map(float, (peaks[j - 1], peaks[j], peaks[j + 1]))
    correction = 0.5 * (right - left) / (2 * center - left - right + 1e-12)
    delay = -(j + correction) / factor
    omega = 2 * np.pi * freq
    rotated = z * np.exp(-1j * omega * delay)
    curvature = np.dot(rotated.real, omega**2)
    if curvature > 0:
        delay += float(np.clip(np.dot(rotated.imag, omega) / curvature, -0.125, 0.125))
    return delay, center


def weighted_median(values, weights):
    order = np.argsort(values)
    return values[order[np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]]


def align(a, b, rate, max_ms=50, local_samples=4, anchor_correlation=0.8):
    if not 0.5 <= anchor_correlation <= 1:
        raise ValueError("高相似窗口相关阈值为 0.5–1")
    if not isinstance(local_samples, int) or not 1 <= local_samples <= 20:
        raise ValueError("局部微移范围为 1–20 个采样点")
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
        rows.append((k / rate + 0.5, j - radius, r))
    if not rows:
        raise Mismatch("找不到有效声音")
    ts, lag, corr = np.array(rows).T
    # High similarity (often vocal-free) windows vote more strongly. Do not
    # require a clean intro or silence in the vocal track.
    weights = np.maximum(abs(corr) - 0.22, 0) ** 2
    if not weights.any():
        raise Mismatch("共同信号不足，请检查伴奏版本和时间轴")
    offset = int(weighted_median(lag, weights))
    if abs(offset) > limit:
        raise Mismatch(f"整体偏移超过 ±{max_ms} ms，请在上游平移")
    centers = ts * rate + offset
    keep = (centers >= 0) & (centers < len(b))
    ts, lag, corr, weights = (v[keep] for v in (ts, lag, corr, weights))
    near = abs(lag - offset) <= local_samples
    polarity = 1 if np.sum(np.sign(corr[near]) * weights[near]) >= 0 else -1
    votes = near & (corr * polarity > 0.22)
    minimum = 1 if length < 4 * rate else 3
    if votes.sum() < minimum:
        raise Mismatch("共同信号不足，请检查伴奏版本和时间轴")
    fine = []
    aligned_corr = []
    for t in ts:
        k = round((t - 0.5) * rate)
        start = max(k, -offset)
        end = min(k + window, len(b) - offset)
        x = a[start:end]
        y = b[start + offset : end + offset] * polarity
        aligned_corr.append(
            float(np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-10))
        )
        fine.append(fine_delay(x, y, local_samples))
    delta, score = np.array(fine).T
    good = (score >= 0.045) & (abs(delta) <= local_samples)
    # A loud lead can hide the coarse peak. In that case require independent
    # broadband confirmation at the same lag across almost the entire track.
    if votes.mean() < 0.25 and (
        (good & (score >= 0.09)).mean() < 0.90 or np.median(score) < 0.2
    ):
        raise Mismatch("共同信号不足，请检查伴奏版本和时间轴")
    conflict = (~good) & (abs(corr) > 0.55) & (~votes)
    if conflict.any():
        raise Mismatch(
            f"约 {ts[conflict][0]:.2f} 秒处局部偏移或极性不一致，请检查剪辑点"
        )
    if good.sum() < max(minimum, len(ts) * 0.65):
        raise Mismatch("频谱一致性不足，请检查伴奏版本和时间轴")
    aligned_corr = np.asarray(aligned_corr)
    anchors = good & votes & (aligned_corr >= anchor_correlation) & (score >= 0.12)
    pooled = False
    # Stable fractional offsets benefit from pooling high-similarity windows.
    # Keep time-varying estimates when genuine drift is measurable.
    residual = median_filter(
        -delta[good], size=min(5, 2 * ((good.sum() - 1) // 2) + 1), mode="nearest"
    )
    if anchors.sum() >= 3:
        baseline = -weighted_median(delta[anchors], weights[anchors] * score[anchors])
        if (
            np.percentile(abs(residual - baseline), 95) < 0.08
            and np.max(abs(residual - baseline)) < 0.2
        ):
            pooled = True
            residual.fill(baseline)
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
        float(np.median(abs(aligned_corr[good]))),
        float(good.mean()),
        weak,
        ts[anchors].tolist(),
        pooled,
    )


def ms(x):
    return np.stack([x.mean(1), (x[:, 1] - x[:, 0]) * 0.5], 1)


def cancel(
    a,
    b,
    F,
    match,
    aggressive=False,
    progress=None,
    *,
    profile_strength=1.0,
    side_guide=0.0,
    multiscale=False,
    multiband=False,
    second_pass=0.0,
    diagnostics=None,
    fit=None,
):
    options = transfer.Options(
        profile_strength, multiscale, multiband, side_guide, second_pass
    )
    guided = 0
    off = match.offset
    ts, ds = match.times, match.delays
    z = np.zeros_like(a)
    m, n = max(0, -off), max(0, off)
    count = min(len(a) - m, len(b) - n)
    z[m : m + count] = b[n : n + count] * match.polarity
    N = transfer.FFT_SIZE
    hop = transfer.HOP
    w = sig.windows.hann(N, sym=False).astype("f")

    def frames(x):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(x, ((N // 2, N), (0, 0))), N, axis=0
        )[::hop]

    A, B = frames(ms(a)), frames(ms(z))

    def spectra(ix):
        if not isinstance(ix, slice):
            ix = np.minimum(ix, len(A) - 1)
        x, y = [rfft(q[ix] * w) for q in (A, B)]
        time = (
            (np.arange(ix.start, ix.start + len(x)) if isinstance(ix, slice) else ix)
            * hop
            / F
        )
        delay = np.interp(time, ts, ds)
        y *= np.exp(-2j * np.pi * delay[:, None, None] * np.fft.rfftfreq(N))

        return x, y

    if fit is not None and fit.replay:
        profile, reference_gain = fit.profile, fit.reference_gain
    else:
        profile, reference_gain = (
            transfer.learn_response(spectra, match.anchors, F, hop)
            if profile_strength
            else (None, 1.0)
        )
        if fit is not None:
            fit.profile, fit.reference_gain = profile, reference_gain
    if diagnostics is not None:
        diagnostics.update(
            multiscale=multiscale,
            multiband=multiband,
            multiband_used=multiband and profile is not None,
            refinement=options.refinement,
            second_pass=options.refinement,
            profile_strength=profile_strength,
            profile_used=profile is not None,
            reference_gain=reference_gain,
            profile_windows=profile[2] if profile is not None else 0,
        )
    o = np.zeros((len(a) + N + N // 2, 2), "f")
    # Extra context for the nested smoothers, held-out pass and suppression.
    margin = 40 if options.refinement else 24
    for l in range(0, len(A), 256):
        ix = slice(max(0, l - margin), l + 256 + margin)
        j = l - ix.start
        sub = slice(j, j + 256)
        x, y = spectra(ix)
        if reference_gain != 1:
            y *= reference_gain

        def curves(key, values, start=ix.start, region=sub):
            if fit is None:
                return values
            return fit.curve(key, values, start, region, len(A))

        h, gate = transfer.estimate(x, y, profile, F, options, curves)
        if gate is not None:
            guided += int(np.count_nonzero(gate[sub]))
        residual = x - y * h
        if aggressive:
            residual = suppress(residual, abs(y) ** 2)
        if progress:
            progress(min(1, (l + 256) / len(A)))
        v = irfft(residual[sub]) * w / 3
        for m, row in enumerate(v):
            k = (l + m) * hop
            o[k : k + N] += row.T
    if diagnostics is not None:
        diagnostics.update(
            side_guide=side_guide,
            side_guided_frames=guided,
            side_coverage=round(guided / len(A), 5),
        )
    m, s = o[N // 2 : N // 2 + len(a)].T
    out = np.stack([m - s, m + s], 1)
    if not np.isfinite(out).all():
        raise ValueError("输出含异常数值")
    scale = min(0.97 / max(float(abs(out).max()), 1e-12), 1.0)
    return out * scale, scale
