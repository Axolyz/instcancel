"""Optional post-cancellation spectral suppression."""

from scipy.ndimage import uniform_filter as uf


def suppress(residual, p):
    en = uf(abs(residual) ** 2, (3, 1, 3)).clip(0)
    noise = uf(p, (3, 1, 3)).clip(0) * 0.065
    noise[:, 0] += en[:, 1]
    gain = 0.10 + 0.90 * uf(en / (en + noise + 1e-9), (3, 1, 3)).clip(0, 1) ** 1.2
    gain[:, 1] *= 0.42
    return residual * gain
