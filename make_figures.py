"""Draw the result figures from results/per_subject.csv into figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).parent
GREY, BLUE = "#9aa0a6", "#1a73e8"


def main():
    df = pd.read_csv(ROOT / "results" / "per_subject.csv")
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    main_cond = df[(df.feature_set == "dwt_coef") & (df.selection == "none") & (~df.leaky)]
    cca = df[df.classifier == "CCA"]
    order = ["SVM", "Bayes", "KNN"]

    # Figure 1: accuracy per subject, best DWT condition vs CCA
    fig, ax = plt.subplots(figsize=(9, 4))
    subjects = sorted(df.subject.unique())
    w = 0.2
    for i, name in enumerate(order):
        s = main_cond[main_cond.classifier == name].set_index("subject").loc[subjects]
        ax.bar([j + (i - 1.5) * w for j in range(len(subjects))], s.accuracy, w, label=name,
               color=GREY, alpha=0.45 + 0.25 * i)
    c = cca.set_index("subject").loc[subjects]
    ax.bar([j + 1.5 * w for j in range(len(subjects))], c.accuracy, w, label="CCA (reference)", color=BLUE)
    ax.axhline(50, color="black", lw=0.8, ls="--")
    ax.text(len(subjects) - 0.5, 51, "chance", ha="right", fontsize=8)
    ax.set_xticks(range(len(subjects)), subjects)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Binary accuracy per subject: DWT coefficients, no selection, vs CCA")
    ax.legend(ncol=4, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "accuracy_per_subject.png", dpi=150)
    print("wrote", out / "accuracy_per_subject.png")


if __name__ == "__main__":
    main()
