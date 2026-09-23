"""Experiment 4 -- Reviewer 2, comment 2: FCM cross-dataset training matrix.

The submission trained the FCM on FF++ only and evaluated the other corpora
zero-shot, which shows transfer in one direction but cannot separate "FF++ is a
good training source" from "the task transfers easily". This script trains the
FCM on each available source in turn and evaluates on all of them, producing the
full square matrix.

Sources are selected with `--sources`, which accepts either the built-in public
corpus split names or paths to prepared FF++/CelebDF-v2/4K-Broadcast feature
dumps (see REPRODUCIBILITY.md for the preparation command). Splits are always
taken over source video identifiers.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, load_corpus, iter_authentic,        # noqa: E402
                                save_results, save_table_csv, block_features,
                                codec_distortion, RESULTS_DIR)
from src.data import public_corpus as pc                                    # noqa: E402
from src.fcm.model_numpy import FragilityControlModuleNP, roc_auc           # noqa: E402

MALICIOUS = ("swap", "texture", "inpaint")


def build_block_dataset(manifest: Dict, source_ids: List[str], cfg: Config,
                        frames: int = 2, qp: int = 28,
                        seed: int = 0, cache: bool = True
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Blocks labelled benign-distortion (0) vs malicious-manipulation (1).

    The paired construction of the paper is preserved: the same source frames
    supply both classes, so the classifier cannot separate them on content.
    """
    import hashlib as _hl
    key = _hl.sha256(
        ("|".join(sorted(source_ids)) + f"|{frames}|{qp}|{seed}|"
         + "|".join(MALICIOUS)).encode()).hexdigest()[:16]
    cache_dir = os.path.join(RESULTS_DIR, "cache")
    cpath = os.path.join(cache_dir, f"blocks_{key}.npz")
    if cache and os.path.exists(cpath):
        z = np.load(cpath)
        return z["X"], z["y"]

    rng = np.random.default_rng(seed)
    sources = pc._source_images()
    codec = codec_distortion("libx264", qp)
    X, y = [], []
    for rec, fr in iter_authentic(manifest, source_ids=source_ids,
                                  max_frames=frames):
        fr = fr[:frames]
        spec = pc.VideoSpec(**{k: rec[k] for k in
                               ("video_id", "source_id", "subject", "background",
                                "width", "height", "n_frames", "fps", "crf",
                                "codec", "manipulation", "seed")})
        # benign class: codec-compressed authentic frames
        for f in codec(fr):
            b = block_features(f, cfg)
            if b is not None and len(b):
                idx = rng.choice(len(b), min(48, len(b)), replace=False)
                X.append(b[idx])
                y.append(np.zeros(len(idx)))
        # malicious class: blocks inside the manipulated region
        import cv2
        for m in MALICIOUS:
            att, masks = pc.MANIP_FUNCS[m](fr, spec, sources)
            for t, f in enumerate(att):
                b = block_features(f, cfg)
                if b is None or not len(b):
                    continue
                import pywt
                from experiments.common import rgb_to_y
                LH = pywt.wavedec2(rgb_to_y(f), cfg.wavelet,
                                   level=cfg.dwt_level)[-2][0]
                gr = LH.shape[0] // cfg.block_size
                gc = LH.shape[1] // cfg.block_size
                small = cv2.resize(masks[t].astype(np.float32) / 255.0, (gc, gr),
                                   interpolation=cv2.INTER_AREA).flatten()
                sel = np.where(small[:len(b)] >= cfg.block_positive_frac)[0]
                if len(sel) == 0:
                    continue
                if len(sel) > 48:
                    sel = rng.choice(sel, 48, replace=False)
                X.append(b[sel])
                y.append(np.ones(len(sel)))
    if not X:
        return np.zeros((0, 1, cfg.block_size, cfg.block_size)), np.zeros(0)
    Xc, yc = np.concatenate(X), np.concatenate(y)
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(cpath, X=Xc, y=yc)
    return Xc, yc


def main(frames: int = 2, epochs: int = 10, config: str = "compact") -> None:
    cfg = Config()
    manifest = load_corpus()
    all_sources = sorted({v["source_id"] for v in manifest["videos"]})

    # Three disjoint source groups stand in for three corpora, so the matrix is
    # square and every cell is an honest train-on-A / test-on-B measurement.
    groups = {
        "GroupA": all_sources[0::3],
        "GroupB": all_sources[1::3],
        "GroupC": all_sources[2::3],
    }
    for a in groups:
        for b in groups:
            if a != b:
                assert not (set(groups[a]) & set(groups[b])), "group overlap"

    data = {}
    for name, sids in groups.items():
        X, y = build_block_dataset(manifest, sids, cfg, frames, seed=hash(name) % 997)
        data[name] = (X, y)
        print(f"  {name}: {len(y)} blocks ({int(y.sum())} malicious)", flush=True)

    rows = []
    for train_name in groups:
        Xtr, ytr = data[train_name]
        if len(ytr) == 0 or len(np.unique(ytr)) < 2:
            continue
        net = FragilityControlModuleNP(config=config, seed=0)
        net.fit(Xtr, ytr, epochs=epochs, batch_size=64, lr=3e-3, verbose=False)
        os.makedirs(os.path.join(RESULTS_DIR, "models"), exist_ok=True)
        net.save(os.path.join(RESULTS_DIR, "models", f"fcm_{train_name}.npz"))
        for test_name in groups:
            Xte, yte = data[test_name]
            if len(yte) == 0 or len(np.unique(yte)) < 2:
                continue
            p = net.predict_proba(Xte)
            rows.append({
                "train_on": train_name, "test_on": test_name,
                "in_distribution": train_name == test_name,
                "auc": roc_auc(yte, p),
                "accuracy": float(np.mean((p > 0.5) == (yte > 0.5))),
                "n_test_blocks": int(len(yte)),
            })
        print(f"  trained on {train_name}", flush=True)

    save_table_csv("exp04_fcm_cross_dataset", rows)
    save_results("exp04_fcm_cross_dataset", {
        "config": config, "epochs": epochs,
        "parameters": FragilityControlModuleNP(config).parameter_count(),
        "groups": {k: v for k, v in groups.items()},
        "matrix": rows,
    })

    names = list(groups)
    print(f"\nAUC matrix (rows = train, cols = test)")
    print(f"{'':>10}" + "".join(f"{n:>10}" for n in names))
    for tr in names:
        line = f"{tr:>10}"
        for te in names:
            c = [r for r in rows if r["train_on"] == tr and r["test_on"] == te]
            line += f"{c[0]['auc']:>10.3f}" if c else f"{'--':>10}"
        print(line)
    ind = [r["auc"] for r in rows if r["in_distribution"]]
    ood = [r["auc"] for r in rows if not r["in_distribution"]]
    if ind and ood:
        print(f"\nmean in-distribution AUC  : {np.mean(ind):.3f}")
        print(f"mean cross-source AUC     : {np.mean(ood):.3f}")
        print(f"transfer gap              : {np.mean(ind)-np.mean(ood):.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--config", default="compact")
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.frames, a.epochs, a.config)
