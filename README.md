<p align="center">
  <img src="docs/assets/header.gif" alt="SVM Network IDS: anomaly-based DDoS detection on CSE-CIC-IDS2018 with scikit-learn" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/scikit--learn-SVC-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn SVC">
  <img src="https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter notebook">
  <img src="https://img.shields.io/badge/status-learning%20project-lightgrey" alt="Status: learning project">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT licence">
</p>

# Anomaly-Based Network Intrusion Detection with SVM

A single Jupyter notebook (`Suport Vector Machine book.ipynb`) that trains a **Support Vector Machine** (scikit-learn `SVC`, RBF kernel) to tell **benign** web traffic from **DDoS (LOIC-HTTP)** traffic, using one day of the public **CSE-CIC-IDS2018** dataset (20 February 2018).

It is a learning project: the notebook walks through cleaning, a grid search for the best settings, and the usual evaluation charts.

<p align="center">
  <img src="docs/assets/usage.gif" alt="Terminal: pip install -r requirements.txt, then jupyter notebook on the SVM notebook" width="80%">
</p>

## What the notebook does

| Step | What happens |
| --- | --- |
| Load | Reads `data_4.csv` (the dataset's `02-20-2018.csv`, renamed) with pandas. |
| Clean | Replaces spaces in column names with `_`, keeps only flows to port 80 or 443 (2,665,877 rows), turns infinite values into NaN and drops any column with NaN, then drops `Timestamp`, `Flow_ID`, `Src_IP` and `Dst_IP`. |
| Label | Maps `Benign` to `0` and `DDoS attacks-LOIC-HTTP` to `1`. |
| Balance | Samples benign rows down to the number of DDoS rows (576,191 each) and shuffles. |
| Subset | Keeps 2,000 rows (`num_data`, adjustable) as `float64`, then splits them 70 / 30 into train and test (`random_state=42`). |
| Grid search | `GridSearchCV` over `C` = 0.1, 1, 10, 100 and `gamma` = `scale`, `auto`, 0.1, 1, 10 with the RBF kernel and 50-fold cross-validation. |
| Evaluate | Accuracy, precision, recall, F1, confusion matrix, classification report, ROC curve, precision-recall curve, and F1 for each value of `C`. |

## Results (original run)

> [!NOTE]
> These numbers and charts are from the original run saved in the notebook. The December 2026 fixes do not change the training steps, but the precision-recall chart title now shows average precision (it showed ROC AUC before). Re-run the notebook to refresh them.

| Metric (600 test rows) | Value |
| --- | --- |
| Best settings | RBF kernel, `C=100`, `gamma='scale'` |
| Accuracy | 0.955 |
| Precision (DDoS) | 0.925 |
| Recall (DDoS) | 0.982 |
| F1 (DDoS) | 0.953 |
| Confusion matrix | 302 true benign, 22 benign flagged as DDoS, 5 DDoS missed, 271 DDoS caught |

<table>
  <tr>
    <td align="center"><img src="img/SVM%20gridserch%20scores.png" width="100%"><br><em>Grid search: mean cross-validation score</em></td>
    <td align="center"><img src="img/confution%20matrix.png" width="100%"><br><em>Confusion matrix</em></td>
    <td align="center"><img src="img/classification%20report.png" width="100%"><br><em>Classification report</em></td>
  </tr>
  <tr>
    <td align="center"><img src="img/Roc%20val.png" width="100%"><br><em>ROC curve</em></td>
    <td align="center"><img src="img/Prescision%20val.png" width="100%"><br><em>Precision-recall curve</em></td>
    <td align="center"><img src="img/F1%20score.png" width="100%"><br><em>F1 score for each C</em></td>
  </tr>
</table>

The data overview chart (`img/data analyse.png`) plots flow duration against forward packets for both classes. `img/accuracy vs time.png` shows accuracy against training plus prediction time.

## Requirements

- Python **3.12 or newer** (needed by numpy 2.5 and scikit-learn 1.10)
- The libraries in [`requirements.txt`](requirements.txt): pandas, numpy, scikit-learn, seaborn, matplotlib and Jupyter Notebook
- The dataset file `02-20-2018.csv` from CSE-CIC-IDS2018. It is not in this repo.
- Enough memory to load the whole CSV with pandas (about 7.9 million rows and 84 columns)

## Setup and usage

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the libraries
pip install -r requirements.txt

# 3. Download 02-20-2018.csv and save it next to the notebook as data_4.csv
#    Kaggle mirror: https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv
#    Original source: https://www.unb.ca/cic/datasets/ids-2018.html

# 4. Open the notebook and run all cells
jupyter notebook "Suport Vector Machine book.ipynb"
```

### Settings you can change in the notebook

| Variable | Default | Meaning |
| --- | --- | --- |
| `num_data` | `2000` | Balanced rows used for training and testing (up to 1,152,382). SVC training time grows fast with this. |
| `test_size` | `0.3` | Share of rows kept for testing. |
| `param_grid` | see above | Kernel, `C` and `gamma` values for the grid search. |
| `cv` | `50` | Cross-validation folds in `GridSearchCV`. |

## Project layout

```text
.
├── Suport Vector Machine book.ipynb   # the whole project
├── requirements.txt                   # library versions for the notebook
├── img/                               # charts and a screenshot from the original run
├── docs/assets/                       # README GIFs
├── CLAUDE.md                          # rules for AI agents working on this repo
└── LICENSE                            # MIT
```

## Known limits

- Features are not scaled before the SVM is trained. A `StandardScaler` example sits at the end of the notebook but is not used by the model.
- The test set is 600 rows from one day of traffic and one attack type, so the scores say little about other attacks or networks.
- The notebook's opening text calls SVM "Long Short Term Memory"; that is a copy slip from the LSTM version.

## Security and data notes

- The dataset is public research data. IP addresses in the saved outputs belong to that dataset's lab network.
- No credentials, keys or personal data are needed or stored. `data_4.csv` and other CSV files are git-ignored.

## Related

- Same dataset with an LSTM network: [Anomaly-Based-NID-using-LSTM](https://github.com/DuseTrive/Anomaly-Based-NID-using-LSTM)

## License

MIT. See [LICENSE](LICENSE).
