"""Kaggle S6E11 — Predicting Credit Card Fraud.

Reference pipeline that reproduces the highest-private-score submission
(``submission_v59_best_single_cv.csv``, private AUC 0.94949).

Modules
-------
common      rank/logit/probit transforms shared by every stage
io          dataset loading, shared 5-fold split, csv alignment
zones       zero-fraud zones (Z1-Z14) and rank-offset helpers
stack       per-fold calibration + nested direct-AUC blend (the v59 core)
assets      SHA256 manifest verification for the reference artifact set
run         command line entry point
"""

__version__ = "1.0.0"
__all__ = ["common", "io", "zones", "stack", "assets", "run"]
