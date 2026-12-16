"""Opt-in corrections in the aligned Mid/Side STFT domain."""

import numpy as np
from scipy.ndimage import uniform_filter as uf


def ramp(values, low, high):
    return np.clip((values - low) / (high - low), 0, 1)


def multiscale(h, x, y, coh):
    """Prefer short estimates on coherent changes, long ones on stable material."""
    power = abs(y) ** 2
    observed = abs(x) ** 2
    cross = x * y.conj()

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


def multiband(h, x, y, profile, rate, strength):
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
    starts = np.unique(np.searchsorted(freqs, [0, 130, 350, 900, 2300, 6000, 12000]))
    starts = starts[starts < len(freqs)]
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
    gain = spread(fit(robust) * confidence) / (spread(confidence) + 1e-6)
    # Revert to the local solution in unsupported bands. Trust the estimate
    # even in vocal bins only if other bins support the same gain.
    level = np.clip(q / (p * gain**2 + 1e-8), 0, 1)
    blend = strength * trust * level * spread(confidence)
    # A band is much wider than a local bin. Do not overwrite a better
    # local phase/EQ fit when the backing is independently observable.
    short = avg(x * ref.conj()) / p
    local_error = abs(short * curve - h)
    band_error = abs(curve * (short - gain))
    veto = ramp(abs(short) * np.sqrt(p / q), 0.85, 0.985) * ramp(
        band_error - local_error, 0, 0.015
    )
    return h + blend * (1 - veto) * (curve * gain - h)


def second_pass(residual, y, coh, strength):
    """Confirm repeatable leakage on both sides of each frame before subtracting."""

    def avg(z):
        return uf(z, (7, 1, 15))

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
    residual[middle] -= y[middle] * correction
    return residual
