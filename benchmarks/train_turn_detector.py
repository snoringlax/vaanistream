# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Train the compact Indic end-of-turn detector on the DEV split only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from benchmarks.turn_detector_data import COMPLETE_CATEGORIES, base_utterances
from benchmarks.turn_detector_dev_extra import DEV_EXTRA
from vaanistream.turn_detector import N_BUCKETS, vectorize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "vaanistream" / "models" / "turn_detector_weights.npz"


FREE_TRAIN_LANGUAGES = {"hindi", "hinglish", "indian_english"}


def dev_training_rows() -> list[tuple[str, bool]]:
    rows = [
        (b.text, b.complete)
        for b in base_utterances()
        if b.split == "dev" and b.language in FREE_TRAIN_LANGUAGES
    ]
    rows += [
        (text, category in COMPLETE_CATEGORIES)
        for lang, category, text in DEV_EXTRA
        if lang in FREE_TRAIN_LANGUAGES
    ]
    return rows


def main() -> None:
    rows = dev_training_rows()
    texts = [t for t, _ in rows]
    labels = np.array([int(c) for _, c in rows])
    X = vectorize(texts)
    best = None
    for alpha_c in (0.3, 1.0, 3.0, 10.0):
        model = LogisticRegression(C=alpha_c, max_iter=5000)
        model.fit(X, labels)
        # Leave-one-language-out on dev to pick regularization honestly.
        langs = sorted({b.language for b in base_utterances() if b.split == "dev" and b.language in FREE_TRAIN_LANGUAGES})
        preds = {}
        dev_bases = [b for b in base_utterances() if b.split == "dev" and b.language in FREE_TRAIN_LANGUAGES]
        extra_rows = [(lang, text, category in COMPLETE_CATEGORIES) for lang, category, text in DEV_EXTRA if lang in FREE_TRAIN_LANGUAGES]
        for lang in langs:
            tr_texts = [b.text for b in dev_bases if b.language != lang] + [t for l, t, _ in extra_rows if l != lang]
            tr_y = [int(b.complete) for b in dev_bases if b.language != lang] + [int(c) for l, _, c in extra_rows if l != lang]
            m = LogisticRegression(C=alpha_c, max_iter=5000).fit(vectorize(tr_texts), tr_y)
            held = [b for b in dev_bases if b.language == lang]
            p = m.predict_proba(vectorize([b.text for b in held]))[:, 1]
            for b, pp in zip(held, p):
                preds[b.uid] = pp
        y = np.array([int(b.complete) for b in dev_bases])
        p = np.array([preds[b.uid] for b in dev_bases])
        auc = roc_auc_score(y, p)
        acc = float(((p >= 0.5) == y).mean())
        print(f"C={alpha_c}: leave-one-language-out dev AUC={auc:.3f} acc={acc:.3f}")
        if best is None or auc > best[1]:
            best = (alpha_c, auc, model)
    alpha_c, auc, model = best
    weights = model.coef_[0].astype(np.float32)
    bias = float(model.intercept_[0])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, weights=weights, bias=np.float32(bias), buckets=np.int32(N_BUCKETS))
    nonzero = int((np.abs(weights) > 1e-6).sum())
    meta = {
        "trained_on": "Hindi, Hinglish, and Indian English dev split + dev extra (never the held-out test split)",
        "training_utterances": len(rows),
        "regularization_C": alpha_c,
        "leave_one_language_out_dev_auc": round(float(auc), 4),
        "buckets": N_BUCKETS,
        "nonzero_weights": nonzero,
        "weights_file_bytes": OUT.stat().st_size,
    }
    (OUT.parent / "turn_detector_training.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
