"""Pairwise binary evaluation with leave-one-block-out cross-validation."""
import itertools

import numpy as np
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from .data import FREQS
from .models import CLASSIFIERS, cca_corr, cca_references, single_tree_selector, tree_selector

PAIRS = list(itertools.combinations(range(12), 2))  # 66 binary problems per subject
N_BLOCKS = 10


def _counts(y_true, y_pred):
    """Confusion counts with the first target of the pair as the positive class (label 1)."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def _pair_data(F, a, b):
    X = np.concatenate([F[a], F[b]])
    y = np.r_[np.ones(N_BLOCKS, int), np.zeros(N_BLOCKS, int)]
    blocks = np.r_[np.arange(N_BLOCKS), np.arange(N_BLOCKS)]
    return X, y, blocks


def _selector(kind, seed=0):
    if kind == "none":
        return None
    if kind == "tree":
        return single_tree_selector(seed)
    if kind == "forest":
        return tree_selector(20, seed)
    raise ValueError(kind)


def evaluate_ml(F, selection="forest", leaky=False, seed=0):
    """F: [target, block, n_features]. Returns rows of confusion counts per (pair, classifier).

    Proper protocol: scaling and feature selection are fitted on the 9 training blocks only, then the
    held-out block is predicted. leaky=True fits the selector on all 20 trials first (a common mistake),
    to show how much it inflates scores.
    """
    rows = []
    for a, b in PAIRS:
        X, y, blocks = _pair_data(F, a, b)
        sums = {name: np.zeros(4, int) for name in CLASSIFIERS}
        leaky_mask = None
        if leaky:
            sel = _selector(selection, seed).fit(StandardScaler().fit_transform(X), y)
            leaky_mask = sel.get_support()
        for k in range(N_BLOCKS):
            tr, te = blocks != k, blocks == k
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
            if leaky:
                Xtr, Xte = Xtr[:, leaky_mask], Xte[:, leaky_mask]
            else:
                sel = _selector(selection, seed)
                if sel is not None:
                    sel.fit(Xtr, y[tr])
                    Xtr, Xte = sel.transform(Xtr), sel.transform(Xte)
            for name, make in CLASSIFIERS.items():
                pred = clone(make()).fit(Xtr, y[tr]).predict(Xte)
                sums[name] += _counts(y[te], pred)
        for name, (tp, tn, fp, fn) in sums.items():
            rows.append(dict(target_a=a, target_b=b, classifier=name, tp=tp, tn=tn, fp=fp, fn=fn))
    return rows


def evaluate_cca(x, n_harmonics=3):
    """Training-free reference: pick whichever of the two frequencies correlates best (CCA)."""
    n = x.shape[-1]
    refs = {c: cca_references(FREQS[c], n, n_harmonics) for c in range(12)}
    rho = np.array([[[cca_corr(x[t, k], refs[c]) for c in range(12)] for k in range(N_BLOCKS)] for t in range(12)])
    rows = []
    for a, b in PAIRS:
        y, pred = [], []
        for t in (a, b):
            for k in range(N_BLOCKS):
                y.append(int(t == a))
                pred.append(int(rho[t, k, a] >= rho[t, k, b]))
        tp, tn, fp, fn = _counts(np.array(y), np.array(pred))
        rows.append(dict(target_a=a, target_b=b, classifier="CCA", tp=tp, tn=tn, fp=fp, fn=fn))
    return rows


def add_metrics(df):
    """Accuracy, precision, recall and F1 (in %) from confusion counts."""
    tot = df.tp + df.tn + df.fp + df.fn
    df["accuracy"] = 100 * (df.tp + df.tn) / tot
    df["precision"] = 100 * df.tp / (df.tp + df.fp).where(lambda s: s > 0)
    df["recall"] = 100 * df.tp / (df.tp + df.fn)
    df["f1"] = 2 * df.precision * df.recall / (df.precision + df.recall)
    return df
