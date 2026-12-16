"""Constrained stereo alignment and adaptive complex subtraction."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal as sig
from scipy.fft import irfft, rfft
from scipy.ndimage import median_filter
from scipy.ndimage import uniform_filter as uf

from . import refine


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


def learn_response(spectra, anchors, rate, hop):
    """Estimate a complex M/S transfer curve from up to 48 similar seconds."""
    if len(anchors) < 3:
        return None
    chosen = np.linspace(0, len(anchors) - 1, min(len(anchors), 48), dtype=int)
    estimates = []
    similarity = []
    for i in chosen:
        center = anchors[i]
        frames = np.rint((center + np.linspace(-0.43, 0.43, 11)) * rate / hop).astype(
            int
        )
        x, y = spectra(frames)

        def band(z):
            return uf(z.mean(axis=0), (1, 21))

        p = band(abs(y) ** 2)
        q = band(abs(x) ** 2)
        cross = band(x * y.conj())
        similarity.append(float(cross.real.sum() / np.sqrt(p.sum() * q.sum() + 1e-12)))
        h = cross / (p + 1e-8)
        valid = (
            (abs(cross) ** 2 > 0.72 * p * q)
            & (p > 1e-5 * p.max() + 1e-7)
            & (abs(h) < 2)
            & (abs(h) > 0.25)
        )
        estimates.append(np.where(valid, h, 0))
    stack = np.array(estimates)
    # Prefer the cleanest windows if several are available. When even the
    # strongest examples are contaminated, reduce the influence of the curve.
    similarity = np.asarray(similarity)
    clean = similarity >= 0.95
    if clean.sum() >= 6:
        stack = stack[clean]
    reliability = float(np.clip((np.sort(similarity)[-3] - 0.80) / 0.16, 0, 1))
    # Median only over coherent estimates. Require repeated support and
    # agreement before allowing the learned filter to affect a band.
    mask = stack == 0

    def median(v):
        return np.ma.median(np.ma.array(v, mask=mask), axis=0).filled(0)

    curve = median(stack.real) + 1j * median(stack.imag)
    scatter = median(abs(stack - curve)) / (abs(curve) + 1e-6)
    support = (~mask).sum(0)
    trust = (
        np.clip((0.25 - scatter) / 0.2, 0, 1)
        * np.minimum(1, support / (0.45 * len(stack)))
        * (support >= 3)
    )
    trust *= reliability
    if not np.any(trust):
        return None
    return curve.astype("F"), trust.astype("f"), len(stack)


def blend_response(h, prior, coh, p, pp, mix_power, profile, strength):
    curve, trust, _ = profile
    # Follow broadband gain changes using only well-matched bins. Weight by
    # amplitude, with a robust second pass so one loud instrument cannot dominate.
    weights = np.sqrt(p) * trust * np.clip((coh - 0.6) / 0.3, 0, 1)

    def fit(w):
        dot = (prior * curve.conj()).real
        return ((w * dot).sum((1, 2)) + 0.01) / (
            (w * abs(curve) ** 2).sum((1, 2)) + 0.01
        )

    gain = fit(weights).clip(0.5, 1.5)
    err = abs(prior - curve * gain[:, None, None])
    gain = uf(fit(weights / (1 + 25 * err**2)).clip(0.5, 1.5), 7)
    target = curve * gain[:, None, None]
    # Local high-coherence estimates take priority. Avoid importing the
    # reference into stretches with no evidence of a shared backing track.
    agreement = (weights / (1 + 25 * abs(prior - target) ** 2)).sum((1, 2))
    gate = np.clip(agreement / (np.sqrt(p).sum((1, 2)) + 1e-7) * 4, 0, 1)
    # Reject a proposed backing track louder than the local mix, especially
    # if an instrument is missing in this version.
    level = np.clip(mix_power / (pp * abs(target) ** 2 + 1e-8), 0, 1)
    blend = (
        strength
        * trust
        * level
        * gate[:, None, None]
        * np.clip((0.985 - coh) / 0.55, 0, 1)
    )
    return h + blend * (target - h)


def guide_mid(h, x, y, profile, strength):
    """Use short-term Side attenuation only where Mid supports linked gain."""
    curve, trust, _ = profile
    ref = y * curve
    power = abs(ref) ** 2
    # Robust projection over trusted Side bins. Check the fit before discarding
    # outliers so a panned singer or changing stereo image can veto the frame.
    side = power[:, 1]
    total = (abs(y) ** 2).sum((1, 2))
    weights = trust[1] * side
    energy = weights.sum(1)
    ratio = (x[:, 1] * ref[:, 1].conj()).real / (side + 1e-8)
    initial = (weights * ratio).sum(1) / (energy + 1e-8)
    difference = x[:, 1] - initial[:, None] * ref[:, 1]
    residual = abs(difference) ** 2
    err = (trust[1] * residual).sum(1) / (energy + 1e-8)
    robust = weights / (1 + 16 * residual / (side + 1e-8))
    gain = (robust * ratio).sum(1) / (robust.sum(1) + 1e-8)
    gate = np.clip((energy / (total + 1e-8) - 0.005) / 0.035, 0, 1)
    gate *= np.clip((0.08 - err) / 0.06, 0, 1)
    gate *= np.clip((0.99 - gain) / 0.07, 0, 1) * np.clip((gain - 0.4) / 0.1, 0, 1)

    # Independent left/right gains leak Mid into Side. Project the Side
    # residual onto the part of Mid not already explained by Side.
    common = trust[0] * trust[1]
    shared = (ref[:, 0] * ref[:, 1].conj()).real
    slope = (common * shared).sum(1) / ((common * side).sum(1) + 1e-8)
    independent = ref[:, 0] - slope[:, None] * ref[:, 1]
    leakage = abs((common * (difference * independent.conj()).real).sum(1)) / (
        (common * abs(independent) ** 2).sum(1) + 1e-8
    )
    gate *= np.clip((0.55 * (1 - gain) - leakage) / (0.3 * abs(1 - gain) + 0.005), 0, 1)

    # Verify the same attenuation in independently coherent Mid bins.
    def smooth(z):
        return uf(z, (3, 11))

    mid = smooth(power[:, 0]).clip(0) + 1e-8
    cross = smooth((x[:, 0] * ref[:, 0].conj()).real)
    observed = smooth(abs(x[:, 0]) ** 2).clip(0)
    corr = cross / np.sqrt(mid * (observed + 1e-8))
    w = trust[0] * np.sqrt(mid) * np.clip((corr - 0.82) / 0.15, 0, 1)
    support = w.sum(1)
    mid_gain = (w * (cross / mid)).sum(1) / (support + 1e-8)
    gate *= np.clip((support / (np.sqrt(mid).sum(1) + 1e-8) - 0.03) / 0.12, 0, 1)
    gate *= np.clip((0.16 - abs(mid_gain - gain)) / 0.10, 0, 1)
    # A stereo-width change alone is not linked compression. Require
    # corroboration across several adjacent frames, not just this FFT.
    evidence = gate * support
    mass = uf(evidence, 13).clip(0)

    def pool(values):
        return uf(evidence * values, 13) / (mass + 1e-6)

    attenuation = pool(1 - gain).clip(0, 1)
    disagreement = pool(abs(mid_gain - gain))
    gate *= np.clip(
        (0.65 * attenuation - disagreement) / (0.4 * attenuation + 0.01), 0, 1
    )
    gate *= strength
    # Never extrapolate an unverified gain through a gap.
    target = curve[0] * gain[:, None]
    level = np.clip(observed / (mid * gain[:, None] ** 2 + 1e-8), 0, 1)
    blend = gate[:, None] * trust[0] * level
    h[:, 0] += blend * (target - h[:, 0])
    return gate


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
):
    if not 0 <= profile_strength <= 1:
        raise ValueError("频响参考强度范围为 0–1")
    if not 0 <= side_guide <= 1:
        raise ValueError("侧声道引导强度范围为 0–1")
    if side_guide and not profile_strength:
        raise ValueError("侧声道引导需要 --profile-strength 大于 0")
    if not 0 <= second_pass <= 1:
        raise ValueError("二次抵消强度范围为 0–1")
    if multiband and not profile_strength:
        raise ValueError("分频补偿需要 --profile-strength 大于 0")
    guided = 0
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

    profile = (
        learn_response(spectra, match.anchors, F, hop) if profile_strength else None
    )
    if diagnostics is not None:
        diagnostics.update(
            multiscale=multiscale,
            multiband=multiband,
            multiband_used=multiband and profile is not None,
            second_pass=second_pass,
            profile_strength=profile_strength,
            profile_used=profile is not None,
            profile_windows=profile[2] if profile is not None else 0,
        )
    o = np.zeros((len(a) + 6144, 2), "f")
    # Extra context for the nested smoothers, held-out pass and suppression.
    margin = 40 if second_pass else 24
    for l in range(0, len(A), 256):
        ix = slice(max(0, l - margin), l + 256 + margin)
        j = l - ix.start
        sub = slice(j, j + 256)
        x, y = spectra(ix)

        def smooth(q):
            return uf(q, (19, 1, 15))

        p = abs(y) ** 2
        q = abs(x) ** 2
        cross = smooth(x * y.conj())
        pp = smooth(p) + 1e-8
        mix_power = smooth(q) + 1e-8
        coh = abs(cross) / np.sqrt(pp * mix_power)
        prior = cross / pp
        wt = 1 / (p + 4 * abs(x - prior * y) ** 2 + 0.0002)
        robust = smooth(wt * x * y.conj()) / (smooth(wt * p) + 1e-8)
        h = 0.28 * prior + 0.72 * robust
        h *= np.minimum(1, 1.13 / (abs(h) + 1e-8)) * np.clip((coh - 0.1) / 0.32, 0, 1)
        if multiscale:
            h = refine.multiscale(h, x, y, coh)
        if profile is not None:
            h = blend_response(
                h, prior, coh, p, pp, mix_power, profile, profile_strength
            )
            if multiband:
                h = refine.multiband(h, x, y, profile, F, profile_strength)
            if side_guide:
                gate = guide_mid(h, x, y, profile, side_guide * profile_strength)
                guided += int(np.count_nonzero(gate[sub]))
        residual = x - y * h
        if second_pass:
            residual = refine.second_pass(residual, y, coh, second_pass)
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
