# Human Activity Recognition

Machine learning group project for **CSCE 4205 / CSCE 5215 — Fall 2026**.

## Overview
Classify six human activities from smartphone accelerometer and gyroscope data using the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), which includes 10,299 samples from 30 participants and 561 engineered features.

## Objectives
- Train and compare at least three machine learning methods.
- Select one method for a focused, controlled experiment.
- Evaluate generalization to participants unseen during training.

## Evaluation
Use participant-separated data splits, with **macro-F1** as the primary metric. Also report accuracy, confusion matrices, performance by participant, and training/prediction times. Fit learned preprocessing on training data only and reserve the test set for final evaluation.

## Deliverables
- **Proposal:** October 30, 2026
- **Presentation:** November 30, 2026
- **Final report and code:** December 4, 2026

Final code will include environment requirements, split definitions, random seeds, reproduction instructions, and team contribution statements.

## Environment
Create a virtual environment in the repo root, activate it, then install the requirements:

```
python -m venv venv
venv\Scripts\activate        # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Add a package to `requirements.txt` when your code starts importing it. The `venv/` folder is ignored by git.

## Data
The dataset is not stored in git. Download it from the [UCI HAR dataset page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), unzip it, and place the contents in `data/raw/UCI HAR Dataset/` so that `train/` and `test/` sit directly inside it.

## Shared participant split
Every method uses the same split, defined in `data/splits/participants.json` and created by `src/make_splits.py` (seed 42).
- **Test:** the dataset's 9 test participants. Used only for the final evaluation.
- **Training:** the 21 training participants, divided into 7 cross-validation folds of 3 participants each. Every fold holds out whole participants.

Load this file instead of re-creating the split.

## Reproducing the results
Run every command from the repo root with the virtual environment active and the data in place (see Environment and Data above). All random steps use seed 42, and every method loads the same split from `data/splits/participants.json`.

| Step | Command |
| --- | --- |
| Logistic classifier | `python models/logistic_regression/logistic_regression.py` |
| PCA with RBF-SVM, validation | `python src/pca_rbf_svm.py` |
| PCA with RBF-SVM, final test (run once) | `python src/pca_rbf_svm.py --final-test` |
| 1D CNN tuning | `python -m models.one_d_CNN.hyperparameter_tuning` |
| 1D CNN final model | `python -m models.one_d_CNN.train_and_evaluate_final_model` |
| Three-method comparison tables and figures | `python -m src.compare_methods` |
| Focused study, all configurations | `python -m models.focused_one_d_CNN.train_and_test_input_configurations` |
| Focused-study tables, then figures | `python -m src.summarize_focused_study`, then `python -m src.plot_focused_study` |

Results are saved in `experiments/`: one folder per method (`logistic`, `pca_rbf_svm`, `one_d_cnn`), `comparison` for the three-method tables and figures, and `focused_study` for the missing-sensor runs. With the same data, split file, seed and software versions, the metrics should closely reproduce ours.

## Software versions
`requirements.txt` does not pin versions, and our computers did not have the same ones.

- Focused study: Python 3.13.15, NumPy 2.5.4, scikit-learn 1.9.1, PyTorch 2.15.0 (CPU), pandas 3.1.1, Matplotlib 3.11.2.
- Logistic classifier: the same Python and NumPy versions.
- PCA with RBF-SVM: Python 3.12.10, NumPy 2.1.1, scikit-learn 1.7.0, pandas 2.2.3.

## Hardware used
Training and prediction times depend on the computer, and the three methods were not all run on the same one, so the times are not a like-for-like comparison between methods. The times inside the focused study can be compared with each other, since all of those runs used the same laptop.

| Method | Computer |
| --- | --- |
| Logistic classifier | Lenovo IdeaPad Slim 5 16AKP10, AMD Ryzen AI 5 340 (6 cores, 12 threads), 16 GB RAM, Windows 11 Home |
| 1D CNN (tuning, final model, focused study) | Dell Inspiron 15 5510, Intel Core i7-11370H (4 cores, 8 threads), 16 GB RAM, Windows 11 |
| PCA with RBF-SVM | Intel Core i7-13620H (10 cores, 16 threads), 32 GB RAM, Windows 11 Home |

All runs used only the CPU. New focused-study runs also record the processor, operating system and thread counts in each `run_config.json`.
