"""Run every subject, feature set and selection method; write results/ CSVs.

Usage: python run_experiment.py [--subjects S001 S002 ...] [--jobs 8]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from ssvep.data import FREQS, FS, load_subject, preprocess  # noqa: E402
from ssvep.evaluate import add_metrics, evaluate_cca, evaluate_ml  # noqa: E402
from ssvep.features import dwt_features, frequency_power_features  # noqa: E402

ROOT = Path(__file__).parent
CONDITIONS = [
    # (feature set, selection, leaky)
    ("dwt_coef", "none", False),
    ("dwt_coef", "tree", False),
    ("dwt_coef", "forest", False),
    ("dwt_freqpow", "none", False),
    ("dwt_freqpow", "tree", False),
    ("dwt_freqpow", "forest", False),
    ("dwt_stats", "tree", False),
    ("dwt_freqpow", "tree", True),
]


def features(x, kind):
    if kind == "dwt_coef":
        return dwt_features(x, "coef")
    if kind == "dwt_stats":
        return dwt_features(x, "stats")
    if kind == "dwt_freqpow":
        return frequency_power_features(x, FREQS, FS)
    raise ValueError(kind)


def run_subject(subject):
    x = preprocess(load_subject(ROOT / "data" / "raw" / f"{subject}.mat"))
    rows = [dict(r, feature_set="none", selection="none", leaky=False) for r in evaluate_cca(x)]
    for feat, sel, leaky in CONDITIONS:
        F = features(x, feat)
        rows += [dict(r, feature_set=feat, selection=sel, leaky=leaky) for r in evaluate_ml(F, sel, leaky)]
    df = pd.DataFrame(rows)
    df.insert(0, "subject", subject)
    print(f"{subject} done", flush=True)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="*", default=[f"S{i:03d}" for i in range(1, 11)])
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        df = pd.concat(pool.map(run_subject, args.subjects), ignore_index=True)
    df = add_metrics(df)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "pairwise_results.csv", index=False)
    keys = ["subject", "feature_set", "selection", "leaky", "classifier"]
    per_subject = df.groupby(keys)[["accuracy", "precision", "recall", "f1"]].mean().reset_index()
    per_subject.to_csv(out / "per_subject.csv", index=False)
    summary = per_subject.groupby(keys[1:])[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"]).round(2)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
