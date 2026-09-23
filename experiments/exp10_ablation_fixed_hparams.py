"""Experiment 10 -- Reviewer 1, additional comment 8: ablation at fixed hyperparameters.

The submitted ablation compared the full system at alpha = 0.15 against the
FCM-free configuration at alpha = 0.18. That confounds two different things:
removing a component, and re-tuning the remainder to compensate. The reported
FCM gain therefore included a tuning effect of unknown size.

This script holds every hyperparameter fixed across all rows, so each row
differs from the next only by the presence or absence of a component. The
re-tuned variant is reported separately and labelled, rather than mixed into
the same table.

Components toggled
  DWT+SVD embedding   always present (it is the carrier)
  neighbourhood pooling   single-bit decision vs pooled Hamming statistic
  FCM                 block-level veto of compression-induced alarms
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, VeriMarkSystem, load_corpus,        # noqa: E402
                                iter_authentic, save_results, save_table_csv,
                                apply_fcm_veto, RESULTS_DIR, Counts)
from src.data import public_corpus as pc                                    # noqa: E402
from src.utils.key_manager import compute_psnr                              # noqa: E402
from src.fcm.model_numpy import FragilityControlModuleNP                    # noqa: E402

MANIPS = ("swap", "texture", "inpaint")


def run_config(cfg: Config, fcm, frames: int, label: str,
               n_sources: int) -> Dict:
    system = VeriMarkSystem(cfg)
    manifest = load_corpus()
    sources = pc._source_images()
    src_ids = sorted({v["source_id"] for v in manifest["videos"]})[:n_sources]

    counts = Counts()
    psnrs, per_video = [], []
    for rec, fr in iter_authentic(manifest, source_ids=src_ids, max_frames=frames):
        fr = fr[:frames]
        wm_frames, metas, wm = system.embed_sequence(fr)
        psnrs.append(float(np.mean([compute_psnr(a, b)
                                    for a, b in zip(fr, wm_frames)])))
        spec = pc.VideoSpec(**{k: rec[k] for k in
                               ("video_id", "source_id", "subject", "background",
                                "width", "height", "n_frames", "fps", "crf",
                                "codec", "manipulation", "seed")})
        for m in ("none",) + MANIPS:
            test = (wm_frames if m == "none"
                    else pc.MANIP_FUNCS[m](wm_frames, spec, sources)[0])
            rates = []
            for t, f in enumerate(test):
                r = system.verify_frame(f, metas[t], wm)
                tmap = r["tamper_map"]
                if fcm is not None:
                    tmap = apply_fcm_veto(f, tmap, cfg, fcm)
                rates.append(float(np.mean(tmap)))
            flagged = float(np.mean(np.array(rates) > cfg.frame_threshold))
            pred = flagged > cfg.video_threshold
            counts.add(pred, m != "none")
            per_video.append({"config": label, "video_id": rec["video_id"],
                              "condition": m, "flag_fraction": flagged,
                              "predicted": pred, "truth": m != "none"})
    d = counts.as_dict()
    d.update(config=label, psnr=float(np.mean(psnrs)),
             alpha=cfg.alpha, radius=cfg.detector_radius,
             tamper_threshold=cfg.tamper_threshold, fcm=fcm is not None)
    return {"summary": d, "per_video": per_video}


def main(n_sources: int = 6, frames: int = 2) -> None:
    model_path = os.path.join(RESULTS_DIR, "models", "fcm_GroupA.npz")
    fcm = (FragilityControlModuleNP.load(model_path)
           if os.path.exists(model_path) else None)

    ALPHA = 0.15          # held fixed across every ablation row
    TAU = 0.25

    configs = [
        ("single_bit_decision",
         Config(alpha=ALPHA, tamper_threshold=TAU, detector_radius=0), None),
        ("pooled_r1", Config(alpha=ALPHA, tamper_threshold=TAU,
                             detector_radius=1), None),
        ("pooled_r2", Config(alpha=ALPHA, tamper_threshold=TAU,
                             detector_radius=2), None),
        ("pooled_r1_plus_FCM", Config(alpha=ALPHA, tamper_threshold=TAU,
                                      detector_radius=1), fcm),
    ]

    rows, per_video = [], []
    for label, cfg, f in configs:
        out = run_config(cfg, f, frames, label, n_sources)
        rows.append(out["summary"])
        per_video += out["per_video"]
        print(f"  {label}: TDA={out['summary']['TDA']:.3f} "
              f"FPR={out['summary']['FPR']:.3f}", flush=True)

    # Re-tuned variant, reported separately and explicitly labelled
    retuned = run_config(Config(alpha=0.18, tamper_threshold=TAU,
                                detector_radius=1), None, frames,
                         "pooled_r1_retuned_alpha0.18", n_sources)
    rows.append(retuned["summary"])
    per_video += retuned["per_video"]

    save_table_csv("exp10_ablation_fixed_hparams", rows)
    save_table_csv("exp10_ablation_per_video", per_video)
    save_results("exp10_ablation_fixed_hparams", {
        "fixed_alpha": ALPHA, "fixed_tamper_threshold": TAU,
        "note": ("All rows except the final one share identical "
                 "hyperparameters; only the component under test changes."),
        "rows": rows,
    })

    print(f"\n{'configuration':>30} {'alpha':>6} {'PSNR':>7} {'TDA':>7} {'FPR':>7}")
    for r in rows:
        print(f"{r['config']:>30} {r['alpha']:>6.2f} {r['psnr']:>7.2f} "
              f"{r['TDA']:>7.3f} {r['FPR']:>7.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=6)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.sources, a.frames)
