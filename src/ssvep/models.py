"""Classifiers, decision-tree feature selection and a CCA reference method."""
import numpy as np
from sklearn.feature_selection import SelectFromModel
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier

from .data import FS


def tree_selector(max_features: int = 20, seed: int = 0):
    """Keep the features a tree ensemble ranks most important (fitted on training folds only).

    A single decision tree trained on 18 trials uses only one or two splits, so it would keep one or two
    features. An ensemble of randomised decision trees gives a stable importance ranking instead.
    """
    trees = ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    return SelectFromModel(trees, max_features=max_features, threshold=-np.inf)


def single_tree_selector(seed: int = 0):
    return SelectFromModel(DecisionTreeClassifier(random_state=seed), threshold=1e-12)


CLASSIFIERS = {
    "SVM": lambda: SVC(kernel="linear", C=1.0),
    "Bayes": lambda: GaussianNB(),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=3),
}


def make_model(name: str, selector="forest", k: int = 20, seed: int = 0):
    steps = [StandardScaler()]
    if selector == "forest":
        steps.append(tree_selector(k, seed))
    elif selector == "tree":
        steps.append(single_tree_selector(seed))
    steps.append(CLASSIFIERS[name]())
    return make_pipeline(*steps)


def cca_references(freq: float, n_samples: int, n_harmonics: int = 3, phase: float = 0.0):
    t = np.arange(n_samples) / FS
    refs = []
    for h in range(1, n_harmonics + 1):
        refs += [np.sin(2 * np.pi * h * freq * t), np.cos(2 * np.pi * h * freq * t)]
    return np.array(refs)


def cca_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Largest canonical correlation between x [ch, t] and y [refs, t]."""
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    qx, _ = np.linalg.qr(x.T)
    qy, _ = np.linalg.qr(y.T)
    return float(np.linalg.svd(qx.T @ qy, compute_uv=False)[0])
