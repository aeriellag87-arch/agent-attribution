"""Attribution classifiers with grouped cross-validation, batch attribution,
open-set rejection and permutation tests.

Splits are grouped by semantic challenge (no challenge appears in both train and
test), so classifiers cannot memorise per-challenge idiosyncrasies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _raw_column(X):
    return X["raw"].fillna("").astype(str).values


def make_clf(name: str, seed: int = 0):
    if name == "text":   # baseline: character n-grams of the raw output (style + content + layout)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import FunctionTransformer
        return make_pipeline(FunctionTransformer(_raw_column),
                             TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                                             max_features=50000),
                             LogisticRegression(max_iter=3000, C=5.0))
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    if name == "centroid":
        return make_pipeline(StandardScaler(), NearestCentroid())
    if name == "calibrated_rf":
        return CalibratedClassifierCV(RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
                                      cv=3, method="isotonic")
    raise ValueError(name)


def grouped_cv_predict(X: pd.DataFrame, y: pd.Series, groups: pd.Series, clf_name: str = "logreg",
                       n_splits: int = 5, seed: int = 0):
    """Return out-of-fold predictions and (where available) class probabilities."""
    classes = np.array(sorted(y.unique()))
    n_splits = min(n_splits, groups.nunique())
    pred = np.empty(len(y), dtype=object)
    proba = np.full((len(y), len(classes)), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        clf = make_clf(clf_name, seed)
        if y.iloc[tr].nunique() < 2:
            pred[te] = y.iloc[tr].iloc[0]
            continue
        clf.fit(X.iloc[tr], y.iloc[tr])
        pred[te] = clf.predict(X.iloc[te])
        if hasattr(clf, "predict_proba"):
            p = clf.predict_proba(X.iloc[te])
            cl = list(clf.classes_) if hasattr(clf, "classes_") else list(clf[-1].classes_)
            for j, c in enumerate(cl):
                proba[te, list(classes).index(c)] = p[:, j]
    return pred, proba, classes


def scores(y, pred) -> dict:
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "chance": 1.0 / len(set(y))}


def bootstrap_ci(y, pred, groups, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Cluster bootstrap over challenges."""
    rng = np.random.default_rng(seed)
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        gs = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        if len(set(y[idx])) < 2:
            continue
        vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def permutation_test(X, y, groups, clf_name="logreg", n_perm: int = 50, seed: int = 0) -> dict:
    """Label-permutation test (labels permuted within challenge groups)."""
    pred, _, _ = grouped_cv_predict(X, y, groups, clf_name)
    obs = balanced_accuracy_score(y, pred)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for g in groups.unique():
            m = (groups == g).values
            yp.iloc[np.where(m)[0]] = rng.permutation(y[m].values)
        pp, _, _ = grouped_cv_predict(X, yp, groups, clf_name)
        null.append(balanced_accuracy_score(yp, pp))
    p = (1 + sum(v >= obs for v in null)) / (1 + n_perm)
    return {"observed": float(obs), "null_mean": float(np.mean(null)), "null_95": float(np.percentile(null, 95)),
            "p_value": float(p), "n_perm": n_perm}


def batch_attribution(proba: np.ndarray, classes: np.ndarray, y: pd.Series, groups: pd.Series,
                      ks=(1, 2, 4, 8, 16), n_draws: int = 300, seed: int = 0) -> dict:
    """Accuracy when k independent observations from the same agent (distinct challenges)
    are pooled by summing out-of-fold log-probabilities."""
    rng = np.random.default_rng(seed)
    logp = np.log(np.clip(np.nan_to_num(proba, nan=1.0 / len(classes)), 1e-6, 1))
    out = {}
    for k in ks:
        correct, total = 0, 0
        for c in classes:
            idx = np.where(y.values == c)[0]
            if len(idx) < k:
                continue
            for _ in range(n_draws // len(classes) + 1):
                pick = rng.choice(idx, k, replace=False)
                guess = classes[np.argmax(logp[pick].sum(0))]
                correct += guess == c
                total += 1
        if total:
            out[int(k)] = correct / total
    return out


def open_set(X, y, groups, clf_name="logreg", thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """Leave-one-class-out: train on all but one agent; the held-out agent's observations
    should be rejected (max prob < threshold). Known-class test observations (grouped CV)
    should be accepted. Reports rejection/acceptance trade-off."""
    classes = sorted(y.unique())
    res = {t: {"unknown_rejected": [], "known_accepted": [], "known_acc_when_accepted": []} for t in thresholds}
    for held in classes:
        known = y != held
        Xk, yk, gk = X[known], y[known], groups[known]
        _, proba_k, cls_k = grouped_cv_predict(Xk, yk, gk, clf_name)
        clf = make_clf(clf_name).fit(Xk, yk)
        pu = clf.predict_proba(X[~known]).max(1)
        pk = np.nan_to_num(proba_k, nan=0).max(1)
        predk = cls_k[np.nan_to_num(proba_k, nan=0).argmax(1)]
        for t in thresholds:
            res[t]["unknown_rejected"].append(float((pu < t).mean()))
            acc_mask = pk >= t
            res[t]["known_accepted"].append(float(acc_mask.mean()))
            if acc_mask.any():
                res[t]["known_acc_when_accepted"].append(float((predk[acc_mask] == yk.values[acc_mask]).mean()))
    return {str(t): {k: float(np.mean(v)) if v else None for k, v in d.items()} for t, d in res.items()}


def abstaining_predict(proba_row: np.ndarray, classes, threshold: float = 0.5, margin: float = 0.1):
    """Return (label | 'INCONCLUSIVE', confidence). Abstains when the top class is not
    confidently separated from the runner-up (observational near-equivalence)."""
    p = np.nan_to_num(proba_row, nan=0)
    order = np.argsort(p)[::-1]
    top, second = p[order[0]], p[order[1]] if len(p) > 1 else 0
    if top < threshold or top - second < margin:
        return "INCONCLUSIVE", float(top)
    return classes[order[0]], float(top)
