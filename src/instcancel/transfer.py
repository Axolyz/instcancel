"""Shared time-varying transfer model. Estimates coefficients, never renders audio."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter as uf

FFT_SIZE = 4096
HOP = 512


def band_starts(rate):
    freq = np.fft.rfftfreq(FFT_SIZE, 1 / rate)
    starts = np.unique(np.searchsorted(freq, [0, 130, 350, 900, 2300, 6000, 12000]))
    return starts[starts < len(freq)]


def reference_gain(gains, similarity):
    """Calibrate only persistent level differences in near-identical passages."""
    clean = np.asarray(gains)[similarity >= 0.97]
    if len(clean) < 3:
        return 1.0
    gain = float(np.median(clean))
    if not 0.25 <= gain <= 4 or abs(20 * np.log10(gain)) < 1:
        return 1.0
    # Require a supermajority within half a dB, including at least three votes.
    agree = np.abs(20 * np.log10(clean / gain)) <= 0.5
    return gain if agree.sum() >= 3 and agree.mean() >= 0.75 else 1.0


def learn_response(spectra, anchors, rate, hop):
    """Estimate a complex M/S transfer curve from up to 48 similar seconds."""
    if len(anchors) < 3:
        return None, 1.0
    chosen = np.linspace(0, len(anchors) - 1, min(len(anchors), 48), dtype=int)
    estimates = []
    similarity = []
    gains = []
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
        gains.append(float(cross.real.sum() / (p.sum() + 1e-8)))
        h = cross / (p + 1e-8)
        valid = (abs(cross) ** 2 > 0.72 * p * q) & (p > 1e-5 * p.max() + 1e-7)
        estimates.append(np.where(valid, h, 0))
    stack = np.array(estimates)
    # Prefer the cleanest windows if several are available. When even the
    # strongest examples are contaminated, reduce the influence of the curve.
    similarity = np.asarray(similarity)
    gain = reference_gain(gains, similarity)
    if gain != 1:
        stack /= gain
    clean = similarity >= 0.95
    if clean.sum() >= 6:
        stack = stack[clean]
    reliability = float(np.clip((np.sort(similarity)[-3] - 0.80) / 0.16, 0, 1))
    # Median only over coherent estimates. Require repeated support and
    # agreement before allowing the learned filter to affect a band.
    mask = (abs(stack) <= 0.25) | (abs(stack) >= 2)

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
        return None, 1.0
    return (curve.astype("F"), trust.astype("f"), len(stack)), gain


def ramp(values, low, high):
    return np.clip((values - low) / (high - low), 0, 1)


def multiscale(h, power, observed, cross, coh):
    """Prefer short estimates on coherent changes, long ones on stable material."""

    def estimate(n):
        def avg(z):
            return uf(z, (n, 1, 15))

        p = avg(power).clip(0) + 1e-8
        c = avg(cross)
        return c / p, abs(c) / np.sqrt(p * (avg(observed).clip(0) + 1e-8))

    short, cs = estimate(5)
    long, cl = estimate(39)
    # Do not chase the much louder vocal when the reference is weak.
    steady = ramp(cl, 0.95, 0.995) * (1 - ramp(abs(long - h), 0.04, 0.18))
    h = h + 0.65 * steady * (long - h)
    change = np.maximum(ramp(cs - coh, 0.001, 0.035), ramp(abs(short - h), 0.02, 0.15))
    fast = ramp(cs, 0.965, 0.998) * change * (1 - ramp(abs(short), 1.13, 1.5))
    return h + 0.88 * fast * (short - h)


def broadband(prior, coh, p, pp, mix_power, profile, strength, curves):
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
    gain = curves("broadband", gain)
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
    return gain, blend


def band_observation(provisional, x, y, profile, rate, strength, base, curves):
    """Track a linked M/S gain in each frequency range relative to the anchor EQ."""
    curve, trust, _ = profile
    ref = y * curve

    def avg(z):
        return uf(z, (5, 1, 11))

    p = avg(abs(ref) ** 2).clip(0) + 1e-8
    q = avg(abs(x) ** 2).clip(0) + 1e-8
    cross = avg((x * ref.conj()).real)
    c = cross / np.sqrt(p * q)
    weights = trust * np.sqrt(p) * ramp(c, 0.78, 0.96)
    ratio = cross / p
    freqs = np.fft.rfftfreq(2 * (p.shape[2] - 1), 1 / rate)
    starts = band_starts(rate)
    centers = [np.mean(group) for group in np.split(freqs, starts[1:])]

    def bands(z):
        return np.add.reduceat(z.sum(axis=1), starts, axis=1)

    def spread(v):
        # Linear interpolation across band centers and short temporal smoothing.
        indices = np.interp(freqs, centers, np.arange(len(centers))).astype("f")
        lo = indices.astype(int)
        k = indices - lo.astype("f")
        v = uf(v, (5, 1))
        return ((1 - k) * v[:, lo] + k * v[:, np.minimum(lo + 1, len(centers) - 1)])[
            :, None, :
        ]

    def fit(w):
        return ((bands(w * ratio) + 1e-5) / (bands(w) + 1e-5)).clip(0.45, 1.4)

    robust = weights / (1 + 36 * (ratio - spread(fit(weights))) ** 2)
    support = bands(robust) / (bands(np.sqrt(p)) + 1e-6)
    confidence = ramp(support, 0.045, 0.24)
    # Fix the scale ambiguity: the full-band fit is the reference, never
    # re-optimised against its own band deviations. Persist ratios, not a
    # second unconstrained absolute envelope.
    relative = curves("band_ratio", fit(robust) / base[:, None])
    support_grid = spread(confidence)
    gain = spread((relative * base[:, None]) * confidence) / (support_grid + 1e-6)
    # Revert to the local solution in unsupported bands. Trust the estimate
    # even in vocal bins only if other bins support the same gain.
    level = np.clip(q / (p * gain**2 + 1e-8), 0, 1)
    blend = strength * trust * level * support_grid
    # A band is much wider than a local bin. Do not overwrite a better
    # local phase/EQ fit when the backing is independently observable.
    short = avg(x * ref.conj()) / p
    local_error = abs(short * curve - provisional)
    band_error = abs(curve * (short - gain))
    veto = ramp(abs(short) * np.sqrt(p / q), 0.85, 0.985) * ramp(
        band_error - local_error, 0, 0.015
    )
    return gain, blend * (1 - veto)


def side_observation(x, y, profile, strength):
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
    level = np.clip(observed / (mid * gain[:, None] ** 2 + 1e-8), 0, 1)
    blend = gate[:, None] * trust[0] * level
    return gain, blend, gate


def refine_fit(h, x, y, coh, strength):
    """Confirm repeatable leakage on both sides of each frame before subtracting."""

    def avg(z):
        return uf(z, (7, 1, 15))

    residual = x - y * h
    cross = avg(residual * y.conj())
    p = avg(abs(y) ** 2).clip(0) + 1e-8
    q = avg(abs(residual) ** 2).clip(0) + 1e-8
    lag = 11
    middle = slice(lag, -lag)
    # The two evidence windows exclude the current STFT frame and one
    # another. Never wrap a correction from the end to the beginning.
    left, right = slice(None, -2 * lag), slice(2 * lag, None)
    fit = cross / p
    c = abs(cross) / np.sqrt(p * q)
    a, b = fit[left], fit[right]
    prediction = (a + b) * 0.5
    match = (prediction.conj() * fit[middle]).real
    consistency = (a * b.conj()).real / (abs(a) * abs(b) + 1e-8)
    gate = ramp(consistency, 0.65, 0.95) * ramp(
        np.minimum(c[left], c[right]), 0.50, 0.80
    )
    gate *= ramp(c[middle], 0.55, 0.85) * ramp(coh[middle], 0.40, 0.8)
    gate *= ramp(abs(prediction), 0.012, 0.045)
    # Limit correction to 12% of the reference amplitude and half the
    # projected residual. Opposite-phase predictions get zero weight.
    cap = np.minimum(
        0.12 / (abs(prediction) + 1e-8), 0.5 * match / (abs(prediction) ** 2 + 1e-8)
    )
    correction = prediction * gate * np.clip(cap, 0, 1) * strength
    h[middle] += correction
    return h


@dataclass(frozen=True)
class Options:
    profile_strength: float = 1.0
    multiscale: bool = False
    multiband: bool = False
    side_guide: float = 0.0
    refinement: float = 0.0

    def __post_init__(self):
        for name, value in (
            ("频响参考", self.profile_strength),
            ("侧声道引导", self.side_guide),
            ("拟合修正", self.refinement),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name}强度范围为 0–1")
        if not self.profile_strength and (self.multiband or self.side_guide):
            raise ValueError("分频补偿和侧声道引导需要 --profile-strength 大于 0")


def combine(local, curve, base, weight, band, side):
    """One convex fit of local complex response and anchored gain observations.

    Side constrains only Mid. Each observation takes a share of the available
    confidence budget. The unclaimed weight belongs to the local estimator.
    """
    if band is None and (side is None or not np.any(side[1])):
        return local + weight * (curve * base[:, None, None] - local)
    gain = base[:, None, None]
    if band is not None:
        value, confidence = band
        weight = weight * (1 - confidence)
        dynamic = weight * gain + confidence * value
        weight += confidence
    else:
        dynamic = weight * gain
    if side is not None:
        value, confidence, _ = side
        weight[:, 0] += confidence * (1 - weight[:, 0])
        dynamic[:, 0] += confidence * (value[:, None] - dynamic[:, 0])
    return (1 - weight) * local + curve * dynamic


def estimate(x, y, profile, rate, options, curves):
    """Estimate one complex transfer H per time, M/S channel and frequency."""

    def smooth(q):
        return uf(q, (19, 1, 15))

    p = abs(y) ** 2
    q = abs(x) ** 2
    raw_cross = x * y.conj()
    cross = smooth(raw_cross)
    pp = smooth(p) + 1e-8
    mix_power = smooth(q) + 1e-8
    coh = abs(cross) / np.sqrt(pp * mix_power)
    prior = cross / pp
    wt = 1 / (p + 4 * abs(x - prior * y) ** 2 + 0.0002)
    robust = smooth(wt * x * y.conj()) / (smooth(wt * p) + 1e-8)
    h = 0.28 * prior + 0.72 * robust
    h *= np.minimum(1, 1.13 / (abs(h) + 1e-8)) * np.clip((coh - 0.1) / 0.32, 0, 1)
    if options.multiscale:
        h = multiscale(h, p, q, raw_cross, coh)

    gate = None
    if profile is not None:
        strength = options.profile_strength
        base, weight = broadband(
            prior, coh, p, pp, mix_power, profile, strength, curves
        )
        band = side = None
        if options.multiband:
            provisional = h + weight * (profile[0] * base[:, None, None] - h)
            band = band_observation(
                provisional, x, y, profile, rate, strength, base, curves
            )
        if options.side_guide:
            side = side_observation(x, y, profile, options.side_guide * strength)
            gate = side[2]
        h = combine(h, profile[0], base, weight, band, side)
    if options.refinement:
        refine_fit(h, x, y, coh, options.refinement)
    return h, gate
