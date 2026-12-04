"""Loading and preprocessing the Tsinghua wearable SSVEP dataset (Zhu et al., 2021)."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch

FS = 250  # Hz, the dataset is already downsampled from 1000 Hz
CHANNELS = ["POz", "PO3", "PO4", "PO5", "PO6", "Oz", "O1", "O2"]
# Target index -> (character, frequency in Hz, phase in pi), from stimulation_information.pdf
TARGETS = [
    ("1", 9.25, 0.0), ("2", 11.25, 0.0), ("3", 13.25, 0.0),
    ("4", 9.75, 0.5), ("5", 11.75, 0.5), ("6", 13.75, 0.5),
    ("7", 10.25, 1.0), ("8", 12.25, 1.0), ("9", 14.25, 1.0),
    ("0", 10.75, 1.5), ("*", 12.75, 1.5), ("#", 14.75, 1.5),
]
FREQS = np.array([t[1] for t in TARGETS])
WET = 1  # electrode index 2 (wet) in MATLAB, 1 in Python
# Epoch = 0.5 s pre-stimulus + 0.14 s visual latency + 2 s stimulus + 0.2 s post.
LATENCY_START = int(round((0.5 + 0.14) * FS))  # sample 160


def load_subject(path: Path) -> np.ndarray:
    """Return wet-electrode epochs as an array [target, block, channel, time] (12, 10, 8, 710)."""
    data = loadmat(path)["data"]  # [8, 710, 2, 10, 12]
    wet = data[:, :, WET, :, :]  # [8, 710, 10, 12]
    return np.transpose(wet, (3, 2, 0, 1))


def preprocess(epochs: np.ndarray, window_s: float = 2.0, band=(6.0, 80.0), notch_hz: float = 50.0) -> np.ndarray:
    """Remove the DC offset, notch mains, band-pass, then cut the window that starts after the visual latency.

    Filtering is done on the whole 2.84 s epoch so the edges of the analysis window are not distorted.
    """
    x = epochs - epochs.mean(axis=-1, keepdims=True)
    b, a = iirnotch(notch_hz, Q=35, fs=FS)
    x = filtfilt(b, a, x, axis=-1)
    b, a = butter(4, band, btype="bandpass", fs=FS)
    x = filtfilt(b, a, x, axis=-1)
    n = int(round(window_s * FS))
    return x[..., LATENCY_START:LATENCY_START + n]
