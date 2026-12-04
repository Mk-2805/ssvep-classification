# Binary classification of SSVEP signals

Code for the revised dissertation *Binary Classification of SSVEP Signals Using Machine Learning*
(DENM100 Extended Research Project, originally 2021, revised 2026).

Pipeline: wet-electrode epochs → DC removal, 50 Hz notch, 6–80 Hz band-pass, 2 s window after the
0.14 s visual latency → Daubechies-4 DWT (5 levels) features → decision-tree feature selection
(fitted on training blocks only) → SVM / Gaussian naive Bayes / KNN, compared with CCA.
Every one of the 66 target pairs is a binary problem, evaluated with leave-one-block-out cross-validation.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_data.py          # subjects S001-S010, ~95 MB, from Tsinghua's BCI site
python run_experiment.py --jobs 8
python make_figures.py
pytest -q
```

## Layout

| Path | What |
| --- | --- |
| `src/ssvep/data.py` | loading and pre-processing |
| `src/ssvep/features.py` | DWT statistics, coefficients and band-power features |
| `src/ssvep/models.py` | tree selectors, SVM/Bayes/KNN, CCA |
| `src/ssvep/evaluate.py` | pairwise leave-one-block-out evaluation and metrics |
| `results/` | `pairwise_results.csv`, `per_subject.csv`, `summary.csv` |
| `figures/` | result figures |

## Data

Zhu, F. et al. (2021) 'An open dataset for wearable SSVEP-based brain-computer interfaces',
*Sensors*, 21(4), 1256. Data: http://bci.med.tsinghua.edu.cn/download.html. The data is not
redistributed here; `download_data.py` fetches it.
