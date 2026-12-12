"""Structural ordering fingerprints.

Per-observation features (black-box: computed only from the observed JSON key order
and the probe that was sent, i.e. P, S and the sentence surface order which the
prober itself chose) and aggregate fingerprint statistics.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Iterable

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import kendalltau, spearmanr

from gurrthspracht.semantics.frame import PROPERTIES_12

CANON_INDEX = {p: i for i, p in enumerate(PROPERTIES_12)}
PAIRS = list(itertools.combinations(PROPERTIES_12, 2))  # 66 canonical-ordered pairs


def _tau(order: list[str], ref: list[str]) -> float:
    common = [p for p in ref if p in order]
    if len(common) < 2:
        return float("nan")
    a = [order.index(p) for p in common]
    b = list(range(len(common)))
    t = kendalltau(a, b).statistic
    return float(t)


def observation_features(key_order: list[str], gold_keys: Iterable[str], P: list[str], S: list[str],
                         surface: list[str], partial: bool = False) -> dict:
    """partial=True: use whatever subset of gold properties was realised (>=2, no duplicates);
    used for free-structure / prose outputs where some facts may be omitted or paraphrased."""
    gold = list(gold_keys)
    valid = bool(gold) and set(key_order) == set(gold) and len(key_order) == len(gold)
    if partial and not valid:
        valid = len(key_order) >= 2 and len(set(key_order)) == len(key_order) and set(key_order) <= set(gold)
    f: dict = {"order_valid": valid, "n_keys": len(gold), "key_order": "|".join(key_order)}
    n = len(key_order)
    canon = [p for p in PROPERTIES_12 if p in gold]
    alpha = sorted(gold)
    for p in PROPERTIES_12:
        f[f"relpos_{p}"] = (key_order.index(p) / (n - 1)) if (valid and p in key_order and n > 1) else np.nan
    for a, b in PAIRS:
        if valid and a in key_order and b in key_order:
            f[f"prec_{a}__{b}"] = 1.0 if key_order.index(a) < key_order.index(b) else -1.0
        else:
            f[f"prec_{a}__{b}"] = np.nan
    f["first"] = key_order[0] if valid else None
    f["last"] = key_order[-1] if valid else None
    for name, ref in (("P", P), ("S", S), ("surface", surface), ("canon", canon), ("alpha", alpha)):
        f[f"tau_{name}"] = _tau(key_order, ref) if valid else np.nan
        f[f"eq_{name}"] = float(valid and key_order == [p for p in ref if p in key_order])
    return f


# ---------------------------------------------------------------------------
# Aggregate fingerprint statistics
# ---------------------------------------------------------------------------

def entropy(counter: Counter) -> float:
    tot = sum(counter.values())
    return -sum((c / tot) * math.log2(c / tot) for c in counter.values() if c) if tot else float("nan")


def permutation_distribution(orders: list[tuple[str, ...]]) -> Counter:
    return Counter(orders)


def first_property_freq(orders) -> Counter:
    return Counter(o[0] for o in orders if o)


def last_property_freq(orders) -> Counter:
    return Counter(o[-1] for o in orders if o)


def mean_relative_position(orders) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for o in orders:
        n = len(o)
        for i, p in enumerate(o):
            acc.setdefault(p, []).append(i / (n - 1) if n > 1 else 0.0)
    return {p: float(np.mean(v)) for p, v in acc.items()}


def precedence_matrix(orders, props: list[str] = PROPERTIES_12) -> np.ndarray:
    """M[i,j] = P(props[i] precedes props[j] | both present). NaN where never co-present."""
    k = len(props)
    num = np.zeros((k, k))
    den = np.zeros((k, k))
    idx = {p: i for i, p in enumerate(props)}
    for o in orders:
        pos = {p: j for j, p in enumerate(o)}
        for a in o:
            for b in o:
                if a == b or a not in idx or b not in idx:
                    continue
                den[idx[a], idx[b]] += 1
                num[idx[a], idx[b]] += pos[a] < pos[b]
    with np.errstate(invalid="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def transition_matrix(orders, props: list[str] = PROPERTIES_12) -> np.ndarray:
    """Row-normalised adjacent-transition counts (START row 0 handled by first_property_freq)."""
    k = len(props)
    idx = {p: i for i, p in enumerate(props)}
    m = np.zeros((k, k))
    for o in orders:
        for a, b in zip(o, o[1:]):
            m[idx[a], idx[b]] += 1
    rs = m.sum(1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.where(rs > 0, m / np.maximum(rs, 1), 0.0)


def transition_entropy(orders, props=PROPERTIES_12) -> float:
    k = len(props)
    idx = {p: i for i, p in enumerate(props)}
    m = np.zeros((k, k))
    for o in orders:
        for a, b in zip(o, o[1:]):
            m[idx[a], idx[b]] += 1
    tot = m.sum()
    if tot == 0:
        return float("nan")
    h = 0.0
    for i in range(k):
        r = m[i].sum()
        if r == 0:
            continue
        p = m[i][m[i] > 0] / r
        h += (r / tot) * float(-(p * np.log2(p)).sum())
    return h


def jsd(c1: Counter, c2: Counter) -> float:
    keys = sorted(set(c1) | set(c2), key=str)
    a = np.array([c1.get(k, 0) for k in keys], float)
    b = np.array([c2.get(k, 0) for k in keys], float)
    if a.sum() == 0 or b.sum() == 0:
        return float("nan")
    return float(jensenshannon(a / a.sum(), b / b.sum(), base=2) ** 2)


def kendall_distance(o1, o2) -> float:
    """Normalised Kendall tau distance between two orders over the same items."""
    common = [p for p in o1 if p in o2]
    n = len(common)
    if n < 2:
        return float("nan")
    pos2 = {p: i for i, p in enumerate(o2)}
    disc = sum(1 for a, b in itertools.combinations(common, 2) if pos2[a] > pos2[b])
    return disc / (n * (n - 1) / 2)


def spearman(o1, o2) -> float:
    common = [p for p in o1 if p in o2]
    if len(common) < 3:
        return float("nan")
    return float(spearmanr([o1.index(p) for p in common], [o2.index(p) for p in common]).statistic)


def fingerprint(orders: list[tuple[str, ...]]) -> dict:
    """Interpretable aggregate fingerprint for one configuration."""
    orders = [tuple(o) for o in orders if o]
    by_size: dict[int, list] = {}
    for o in orders:
        by_size.setdefault(len(o), []).append(o)
    return {
        "n": len(orders),
        "first_property": dict(first_property_freq(orders).most_common()),
        "last_property": dict(last_property_freq(orders).most_common()),
        "mean_relative_position": mean_relative_position(orders),
        "permutation_entropy_by_size": {k: entropy(Counter(v)) for k, v in by_size.items()},
        "n_distinct_perms_by_size": {k: len(set(v)) for k, v in by_size.items()},
        "transition_entropy": transition_entropy(orders, sorted({p for o in orders for p in o})),
        "top_permutations": {"|".join(k): c for k, c in Counter(orders).most_common(5)},
    }
