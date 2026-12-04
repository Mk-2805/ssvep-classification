"""Discrete wavelet transform (Daubechies-4, 5 levels) features."""
import numpy as np
import pywt

WAVELET = "db4"
LEVEL = 5
BAND_NAMES = ["A5", "D5", "D4", "D3", "D2", "D1"]


def band_ranges(fs: float, level: int = LEVEL):
    """Nominal frequency range (Hz) of each DWT sub-band at sampling rate fs."""
    ranges = {"A5": (0.0, fs / 2 ** (level + 1))}
    for j in range(level, 0, -1):
        ranges[f"D{j}"] = (fs / 2 ** (j + 1), fs / 2 ** j)
    return ranges


def _stats(c: np.ndarray) -> np.ndarray:
    """Six statistics per sub-band, the usual set for wavelet EEG features."""
    return np.stack([
        np.mean(np.abs(c), axis=-1),          # mean absolute value
        np.mean(c ** 2, axis=-1),             # average power
        np.std(c, axis=-1),                   # standard deviation
        np.max(c, axis=-1),                   # maximum
        np.min(c, axis=-1),                   # minimum
        np.log(np.sum(c ** 2, axis=-1) + 1e-12),  # log energy
    ], axis=-1)


def dwt_features(x: np.ndarray, kind: str = "coef", bands=("D4", "D3")) -> np.ndarray:
    """x: [..., channel, time] -> [..., n_features].

    kind="stats": 6 statistics x 6 sub-bands x channels (amplitude only, phase is lost).
    kind="coef":  the raw wavelet coefficients of the chosen sub-bands for every channel. SSVEPs are
                  phase-locked to the flicker, so the coefficients keep both frequency and phase.
    """
    coeffs = pywt.wavedec(x, WAVELET, level=LEVEL, axis=-1, mode="symmetric")
    named = dict(zip(BAND_NAMES, coeffs))
    if kind == "stats":
        f = np.concatenate([_stats(named[b]) for b in BAND_NAMES], axis=-1)  # [..., ch, 36]
    elif kind == "coef":
        f = np.concatenate([named[b] for b in bands], axis=-1)
    else:
        raise ValueError(kind)
    return f.reshape(*f.shape[:-2], -1)


def dwt_band_signal(x: np.ndarray, keep=("D4", "D3")) -> np.ndarray:
    """Rebuild the signal from the chosen sub-bands only (wavelet band-pass), same length as x."""
    coeffs = pywt.wavedec(x, WAVELET, level=LEVEL, axis=-1, mode="symmetric")
    coeffs = [c if name in keep else np.zeros_like(c) for name, c in zip(BAND_NAMES, coeffs)]
    return pywt.waverec(coeffs, WAVELET, axis=-1, mode="symmetric")[..., : x.shape[-1]]


def frequency_power_features(x: np.ndarray, freqs, fs: float, n_harmonics: int = 2) -> np.ndarray:
    """Amplitude of the DWT band signal at every stimulus frequency and its harmonics, per channel.

    x: [..., channel, time] -> [..., channel * len(freqs) * n_harmonics]. The amplitude is measured at
    the exact frequency (a single-bin Fourier projection), so the 0.25 Hz spacing is not lost to FFT bins.
    """
    s = dwt_band_signal(x)
    t = np.arange(s.shape[-1]) / fs
    feats = []
    for f in freqs:
        for h in range(1, n_harmonics + 1):
            basis = np.exp(-2j * np.pi * h * f * t)
            feats.append(np.abs(s @ basis) * 2 / len(t))
    f = np.stack(feats, axis=-1)  # [..., ch, n_freq * n_harm]
    return f.reshape(*f.shape[:-2], -1)
