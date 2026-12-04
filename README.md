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

## Results (S001–S010, wet electrodes, mean ± SD over subjects)

| Pipeline | SVM | Bayes | KNN |
| --- | --- | --- | --- |
| DWT coefficients, no selection | **79.1 ± 11.1** | 73.0 ± 11.8 | 70.9 ± 11.6 |
| DWT band power, tree ensemble | 73.9 ± 11.8 | 73.9 ± 12.4 | 73.5 ± 12.2 |
| DWT band power, single tree | 68.5 ± 10.9 | 68.5 ± 11.1 | 67.8 ± 11.2 |
| DWT statistics, single tree (2021 method) | 54.7 ± 4.6 | 54.0 ± 4.9 | 53.8 ± 4.3 |
| *Leaky: selector fitted on all data* | *82.4 ± 6.7* | *82.9 ± 6.9* | *83.2 ± 6.8* |
| CCA reference (no training) | 96.8 ± 3.7 | | |

Accuracy in %, averaged over all 66 target pairs. Full tables in `results/`.

![Accuracy per subject](figures/accuracy_per_subject.png)
