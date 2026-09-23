"""Experiment 5 -- Reviewer 3 comment 5, Reviewer 1 additional comment 5.

Held-out-family protocol. One manipulation family is removed entirely from the
FCM's malicious training set, the FCM alone is retrained with every other part
of the pipeline frozen, and detection is evaluated on the held-out family. The
gap against the seen-family baseline measures how much of the detector's
performance depends on having seen that manipulation before.

The texture-re-synthesis family is the analogue of NeuralTextures in the public
corpus: it re-renders surface detail while leaving all geometry untouched,
which is what makes NeuralTextures the hardest family for artefact-based
detectors. Use `--holdout` to nominate a different family.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, load_corpus, save_results,          # noqa: E402
                                save_table_csv, RESULTS_DIR)
from experiments.exp04_fcm_cross_dataset import build_block_dataset         # noqa: E402
from src.data import public_corpus as pc                                    # noqa: E402
from src.fcm.model_numpy import FragilityControlModuleNP, roc_auc           # noqa: E402

FAMILIES = ("swap", "texture", "inpaint")


def build_with_families(manifest: Dict, source_ids: List[str], cfg: Config,
                        families: Tuple[str, ...], frames: int, seed: int):
    """Wrapper that restricts the malicious classes to `families`."""
    import experiments.exp04_fcm_cross_dataset as e4
    saved = e4.MALICIOUS
    e4.MALICIOUS = families
    try:
        return build_block_dataset(manifest, source_ids, cfg, frames, seed=seed)
    finally:
        e4.MALICIOUS = saved


def main(holdout: str = "texture", frames: int = 2, epochs: int = 10) -> None:
    cfg = Config()
    manifest = load_corpus()
    splits = pc.video_level_splits(manifest, seed=7)
    train_src, test_src = splits["train"] + splits["val"], splits["test"]
    assert not (set(train_src) & set(test_src)), "source leakage"

    seen = tuple(f for f in FAMILIES if f != holdout)
    print(f"held-out family: {holdout} | trained on: {seen}")

    # Training sets: with and without the held-out family
    X_all, y_all = build_with_families(manifest, train_src, cfg, FAMILIES, frames, 11)
    X_ho, y_ho = build_with_families(manifest, train_src, cfg, seen, frames, 11)

    # Test sets: the held-out family alone, and a seen family for reference
    Xt_ho, yt_ho = build_with_families(manifest, test_src, cfg, (holdout,), frames, 22)
    Xt_seen, yt_seen = build_with_families(manifest, test_src, cfg, seen, frames, 22)
    print(f"blocks: train_all={len(y_all)} train_holdout={len(y_ho)} "
          f"test_{holdout}={len(yt_ho)} test_seen={len(yt_seen)}", flush=True)

    rows = []
    for label, (X, y) in (("trained_with_family", (X_all, y_all)),
                          ("family_held_out", (X_ho, y_ho))):
        if len(np.unique(y)) < 2:
            continue
        net = FragilityControlModuleNP(config="compact", seed=0)
        net.fit(X, y, epochs=epochs, batch_size=64, lr=3e-3, verbose=False)
        os.makedirs(os.path.join(RESULTS_DIR, "models"), exist_ok=True)
        net.save(os.path.join(RESULTS_DIR, "models", f"fcm_{label}_{holdout}.npz"))
        for tname, (Xt, yt) in ((f"test_{holdout}", (Xt_ho, yt_ho)),
                                ("test_seen_families", (Xt_seen, yt_seen))):
            if len(np.unique(yt)) < 2:
                continue
            p = net.predict_proba(Xt)
            rows.append({
                "training": label, "evaluation": tname,
                "auc": roc_auc(yt, p),
                "accuracy": float(np.mean((p > 0.5) == (yt > 0.5))),
                "recall_on_malicious": float(np.mean(p[yt > 0.5] > 0.5)),
                "n": int(len(yt)),
            })
        print(f"  finished {label}", flush=True)

    def pick(tr, ev):
        c = [r for r in rows if r["training"] == tr and r["evaluation"] == ev]
        return c[0] if c else None

    a = pick("trained_with_family", f"test_{holdout}")
    b = pick("family_held_out", f"test_{holdout}")
    gap = (a["auc"] - b["auc"]) if (a and b) else float("nan")

    save_table_csv("exp05_unseen_manipulation", rows)
    save_results("exp05_unseen_manipulation", {
        "holdout_family": holdout, "seen_families": list(seen),
        "generalisation_gap_auc": gap, "rows": rows,
        "split_unit": "source_id",
    })

    print(f"\n{'training':>22} {'evaluation':>22} {'AUC':>7} {'recall':>8}")
    for r in rows:
        print(f"{r['training']:>22} {r['evaluation']:>22} "
              f"{r['auc']:>7.3f} {r['recall_on_malicious']:>8.3f}")
    if a and b:
        print(f"\nGeneralisation gap on unseen '{holdout}': "
              f"{a['auc']:.3f} -> {b['auc']:.3f}  (drop {gap:.3f} AUC)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default="texture", choices=list(FAMILIES))
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.holdout, a.frames, a.epochs)
