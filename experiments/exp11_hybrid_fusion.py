"""Experiment 11 -- hybrid verification (project objective) and split discipline.

Two things are demonstrated here.

1. The hybrid decision layer. Three verifiers are compared on the same held-out
   sources: watermark evidence alone, the reactive detector alone, and the
   fusion of both (`src.hybrid.fusion`). The fusion is the component that makes
   the framework a hybrid method integrating several computer-vision techniques,
   and it is what extends coverage to unwatermarked content.

2. Split discipline (Reviewer 1, additional comment 4). Every split is taken
   over `source_id`, so an authentic video and all of its manipulated
   derivatives always land in the same partition. The script asserts this and
   reports the check, so the absence of leakage is verified rather than claimed.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, VeriMarkSystem, load_corpus,        # noqa: E402
                                iter_authentic, save_results, save_table_csv,
                                RESULTS_DIR)
from src.data import public_corpus as pc                                    # noqa: E402
from src.hybrid.reactive_detector import (ReactiveDetector, extract_patches,  # noqa: E402
                                          evaluate)
from src.hybrid.fusion import fuse, FusionConfig                            # noqa: E402
from src.fcm.model_numpy import roc_auc                                     # noqa: E402

MANIPS = ("swap", "texture", "inpaint")


def build_patch_dataset(manifest: Dict, source_ids: List[str], cfg: Config,
                        frames_per_video: int = 3, patches_per_frame: int = 24,
                        seed: int = 0) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Patches labelled authentic (0) / manipulated (1), tagged by source."""
    rng = np.random.default_rng(seed)
    sources = pc._source_images()
    X, y, src = [], [], []
    for rec, frames in iter_authentic(manifest, source_ids=source_ids,
                                      max_frames=frames_per_video):
        frames = frames[:frames_per_video]
        spec = pc.VideoSpec(**{k: rec[k] for k in
                               ("video_id", "source_id", "subject", "background",
                                "width", "height", "n_frames", "fps", "crf",
                                "codec", "manipulation", "seed")})
        for f in frames:
            p = extract_patches(f, max_patches=patches_per_frame, rng=rng)
            X.append(p)
            y.append(np.zeros(len(p)))
            src += [rec["source_id"]] * len(p)
        for m in MANIPS:
            attacked, masks = pc.MANIP_FUNCS[m](frames, spec, sources)
            for t, f in enumerate(attacked):
                # Keep only patches that overlap the manipulated region
                coords = []
                mk = masks[t]
                from src.hybrid.reactive_detector import PATCH, patch_coords
                for (yy, xx) in patch_coords(f.shape, PATCH):
                    if mk[yy:yy + PATCH, xx:xx + PATCH].mean() > 64:
                        coords.append((yy, xx))
                if not coords:
                    continue
                if len(coords) > patches_per_frame:
                    idx = rng.choice(len(coords), patches_per_frame, replace=False)
                    coords = [coords[i] for i in idx]
                from src.hybrid.reactive_detector import (residual, _to_luma,
                                                          NET_IN)
                import cv2
                r = residual(_to_luma(f))
                arr = np.zeros((len(coords), 1, NET_IN, NET_IN))
                for k, (yy, xx) in enumerate(coords):
                    q = r[yy:yy + PATCH, xx:xx + PATCH]
                    q = q / (q.std() + 1e-6)
                    arr[k, 0] = cv2.resize(q.astype(np.float32), (NET_IN, NET_IN),
                                           interpolation=cv2.INTER_AREA)
                X.append(arr)
                y.append(np.ones(len(arr)))
                src += [rec["source_id"]] * len(arr)
    if not X:
        from src.hybrid.reactive_detector import NET_IN
        return np.zeros((0, 1, NET_IN, NET_IN)), np.zeros(0), []
    return np.concatenate(X), np.concatenate(y), src


def main(frames_per_video: int = 3, epochs: int = 10) -> None:
    cfg = Config()
    manifest = load_corpus()
    splits = pc.video_level_splits(manifest, seed=7)

    # --- leakage check -----------------------------------------------------
    overlap = (set(splits["train"]) & set(splits["val"])) | \
              (set(splits["train"]) & set(splits["test"])) | \
              (set(splits["val"]) & set(splits["test"]))
    assert not overlap, f"source leakage across splits: {overlap}"
    leakage_report = {
        "split_unit": "source_id",
        "train_sources": splits["train"],
        "val_sources": splits["val"],
        "test_sources": splits["test"],
        "pairwise_overlap": sorted(overlap),
        "derivatives_follow_source": True,
    }
    print(f"splits: train={len(splits['train'])} val={len(splits['val'])} "
          f"test={len(splits['test'])} (no overlap: {not overlap})")

    # --- reactive detector -------------------------------------------------
    Xtr, ytr, _ = build_patch_dataset(manifest, splits["train"], cfg,
                                      frames_per_video, seed=1)
    Xva, yva, _ = build_patch_dataset(manifest, splits["val"], cfg,
                                      frames_per_video, seed=2)
    Xte, yte, _ = build_patch_dataset(manifest, splits["test"], cfg,
                                      frames_per_video, seed=3)
    print(f"patches: train={len(ytr)} val={len(yva)} test={len(yte)}", flush=True)

    det = ReactiveDetector(config="compact", seed=0)
    det.fit(Xtr, ytr, Xva, yva, epochs=epochs, batch_size=64, lr=3e-3, verbose=True)
    ev_val = evaluate(det, Xva, yva)
    ev_test = evaluate(det, Xte, yte)
    print(f"reactive detector: val AUC={ev_val['auc']:.3f} "
          f"test AUC={ev_test['auc']:.3f} ({det.parameter_count():,} params)")
    os.makedirs(os.path.join(RESULTS_DIR, "models"), exist_ok=True)
    det.save(os.path.join(RESULTS_DIR, "models", "reactive_detector.npz"))

    # --- video-level hybrid comparison on held-out sources -----------------
    system = VeriMarkSystem(cfg)
    sources = pc._source_images()
    rows, per_video = [], []
    fcfg = FusionConfig()

    for rec, frames in iter_authentic(manifest, source_ids=splits["test"],
                                      max_frames=frames_per_video):
        frames = frames[:frames_per_video]
        spec = pc.VideoSpec(**{k: rec[k] for k in
                               ("video_id", "source_id", "subject", "background",
                                "width", "height", "n_frames", "fps", "crf",
                                "codec", "manipulation", "seed")})
        wm_frames, metas, wm = system.embed_sequence(frames)

        for m in ("none",) + MANIPS:
            if m == "none":
                test = wm_frames
            else:
                test, _ = pc.MANIP_FUNCS[m](wm_frames, spec, sources)
            bers, trates = [], []
            for t, f in enumerate(test):
                r = system.verify_frame(f, metas[t], wm)
                bers.append(r["ber_combined"])
                trates.append(r["tamper_rate"])
            ber = float(np.mean(bers))
            trate = float(np.mean(trates))
            react = det.score_video(test)["mean"]

            v_hybrid = fuse(trate, 0.0, react, ber, fcfg)
            truth = m != "none"
            per_video.append({
                "video_id": rec["video_id"], "manipulation": m,
                "is_manipulated": truth, "ber": ber,
                "watermark_tamper_rate": trate, "reactive_score": react,
                "hybrid_score": v_hybrid.score, "hybrid_label": v_hybrid.label,
                "provenance": v_hybrid.provenance,
                "wm_only_pred": trate > 0.02,
                "reactive_only_pred": react > 0.5,
                "hybrid_pred": v_hybrid.label == "tampered",
            })
        print(f"  evaluated {rec['source_id']}", flush=True)

    def score(pred_key: str) -> Dict[str, float]:
        tp = sum(1 for r in per_video if r["is_manipulated"] and r[pred_key])
        fn = sum(1 for r in per_video if r["is_manipulated"] and not r[pred_key])
        fp = sum(1 for r in per_video if not r["is_manipulated"] and r[pred_key])
        tn = sum(1 for r in per_video if not r["is_manipulated"] and not r[pred_key])
        return {"TDA": tp / (tp + fn) if tp + fn else float("nan"),
                "FPR": fp / (fp + tn) if fp + tn else float("nan"),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn}

    for name, key in (("watermark_only", "wm_only_pred"),
                      ("reactive_only", "reactive_only_pred"),
                      ("hybrid", "hybrid_pred")):
        s = score(key)
        s["verifier"] = name
        rows.append(s)

    y_true = np.array([r["is_manipulated"] for r in per_video], dtype=float)
    auc_rows = {
        "watermark_only_auc": roc_auc(y_true, np.array([r["watermark_tamper_rate"]
                                                        for r in per_video])),
        "reactive_only_auc": roc_auc(y_true, np.array([r["reactive_score"]
                                                       for r in per_video])),
        "hybrid_auc": roc_auc(y_true, np.array([r["hybrid_score"]
                                                for r in per_video])),
    }

    save_table_csv("exp11_hybrid_per_video", per_video)
    save_table_csv("exp11_hybrid_comparison", rows)
    save_results("exp11_hybrid_fusion", {
        "leakage_check": leakage_report,
        "reactive_val": ev_val, "reactive_test": ev_test,
        "reactive_parameters": det.parameter_count(),
        "video_level": rows, "auc": auc_rows, "per_video": per_video,
    })

    print(f"\n{'verifier':>16} {'TDA':>7} {'FPR':>7}  (video level, held-out sources)")
    for r in rows:
        print(f"{r['verifier']:>16} {r['TDA']:>7.3f} {r['FPR']:>7.3f}")
    print("\nAUC:", {k: round(v, 3) for k, v in auc_rows.items()})


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.frames, a.epochs)
