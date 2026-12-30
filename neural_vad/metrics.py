# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Frame-level voice activity detection metrics."""

from __future__ import annotations

import numpy as np


def _as_binary(labels: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    array = np.asarray(labels).reshape(-1)
    if array.dtype == np.bool_:
        return array.astype(np.int32)
    return (array >= threshold).astype(np.int32)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    labels = _as_binary(y_true)
    scores = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if labels.size == 0 or labels.min() == labels.max():
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(labels, scores))
    except Exception:
        order = np.argsort(scores)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
        pos = labels == 1
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        sum_ranks = float(ranks[pos].sum())
        return (sum_ranks - n_pos * (n_pos + 1) / 2.0) / max(n_pos * n_neg, 1)


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    truth = _as_binary(y_true)
    pred = _as_binary(y_pred)
    tp = int(np.sum((truth == 1) & (pred == 1)))
    fp = int(np.sum((truth == 0) & (pred == 1)))
    fn = int(np.sum((truth == 1) & (pred == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def far_at_miss_rate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    miss_rate: float,
) -> float:
    """False-alarm rate at a target miss rate.

    Miss rate is the fraction of speech frames labeled as non-speech.
    False-alarm rate is the fraction of non-speech frames labeled as speech.
    The operating point is the lowest false-alarm rate among thresholds whose
    miss rate is at most the target.
    """
    truth = _as_binary(y_true)
    scores = np.asarray(y_score, dtype=np.float64).reshape(-1)
    speech = truth == 1
    noise = truth == 0
    n_speech = int(speech.sum())
    n_noise = int(noise.sum())
    if n_speech == 0 or n_noise == 0:
        return float("nan")
    thresholds = np.unique(scores)
    thresholds = np.concatenate([[scores.max() + 1e-6], thresholds, [scores.min() - 1e-6]])
    best = 1.0
    found = False
    for threshold in thresholds:
        pred = scores >= threshold
        fn = int(np.sum(speech & ~pred))
        fp = int(np.sum(noise & pred))
        current_miss = fn / n_speech
        current_far = fp / n_noise
        if current_miss <= miss_rate + 1e-12:
            found = True
            best = min(best, current_far)
    return float(best if found else 1.0)


def summarize_scores(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    pred = (np.asarray(y_score).reshape(-1) >= threshold).astype(np.int32)
    return {
        "roc_auc": roc_auc(y_true, y_score),
        "f1": f1_score(y_true, pred),
        "far_at_1pct_miss": far_at_miss_rate(y_true, y_score, 0.01),
        "far_at_5pct_miss": far_at_miss_rate(y_true, y_score, 0.05),
    }
