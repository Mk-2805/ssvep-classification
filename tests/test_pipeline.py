import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from ssvep.data import FS, preprocess  # noqa: E402
from ssvep.evaluate import add_metrics  # noqa: E402
from ssvep.features import band_ranges, dwt_features, frequency_power_features  # noqa: E402
from ssvep.models import cca_corr, cca_references  # noqa: E402


def synthetic(freq, n=710, ch=8, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    return np.sin(2 * np.pi * freq * t) + noise * rng.standard_normal((ch, n)) + 1000.0


def test_band_ranges_at_250hz():
    r = band_ranges(250)
    assert r["D4"] == (7.8125, 15.625)  # all stimulus frequencies (9.25-14.75 Hz) sit in D4
    assert r["D3"] == (15.625, 31.25)
    assert r["D1"] == (62.5, 125.0)


def test_preprocess_shape_and_offset():
    x = preprocess(synthetic(10.25)[None])
    assert x.shape == (1, 8, 500)
    assert abs(x.mean()) < 0.05  # DC offset removed


def test_feature_shapes():
    x = preprocess(synthetic(10.25)[None])
    assert dwt_features(x, "stats").shape == (1, 8 * 6 * 6)
    assert dwt_features(x, "coef").shape == (1, 8 * (37 + 68))
    assert frequency_power_features(x, [9.25, 10.25], FS).shape == (1, 8 * 2 * 2)


def test_frequency_power_peaks_at_true_frequency():
    x = preprocess(synthetic(12.75, noise=0.1)[None])
    f = frequency_power_features(x, [12.25, 12.75, 13.25], FS, n_harmonics=1).reshape(8, 3)
    assert (f.argmax(axis=1) == 1).all()


def test_cca_prefers_true_frequency():
    x = preprocess(synthetic(11.25)[None])[0]
    assert cca_corr(x, cca_references(11.25, 500)) > cca_corr(x, cca_references(11.75, 500))


def test_metrics():
    import pandas as pd
    df = add_metrics(pd.DataFrame([dict(tp=8, tn=9, fp=1, fn=2)]))
    assert df.accuracy[0] == 85.0
    assert round(df.precision[0], 2) == 88.89
    assert df.recall[0] == 80.0
