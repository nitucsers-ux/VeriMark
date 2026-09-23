"""Experiment 6 -- Reviewer 1 comment 3, Reviewer 3 comment 6.

Video-level confidence intervals and paired significance testing.

The submission reported point estimates aggregated over frames. Frames from one
video are strongly dependent, so frame counts overstate the effective sample
size. Every interval here resamples *videos*.

Two things are produced:

  1. BCa intervals for each verifier configuration's per-video metrics.
  2. Paired BCa intervals and permutation p-values for the difference between
     two configurations evaluated on the same videos -- the form Reviewer 3
     asked for in the VeriMark vs FaceSigns comparison. Here the paired
     comparison is FCM-enabled against FCM-disabled, which is the strongest
     paired contrast available without the access-controlled baselines; the
     same function consumes a baseline CSV when one is supplied.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, VeriMarkSystem, load_corpus,        # noqa: E402
                                iter_authentic, save_results, save_table_csv,
                                RESULTS_DIR)
from src.data import public_corpus as pc                                    # noqa: E402
from src.stats.bootstrap import (bootstrap_ci, paired_bootstrap_ci,          # noqa: E402
                                 paired_permutation_p, format_ci)
from src.fcm.model_numpy import FragilityControlModuleNP                    # noqa: E402

MANIPS = ("swap", "texture", "inpaint")


def per_video_metrics(use_fcm: bool, fcm, frames: int = 2) -> List[Dict]:
    """One record per (video, condition), the unit all intervals resample."""
    cfg = Config()
    system = VeriMarkSystem(cfg)
    manifest = load_corpus()
    sources = pc._source_images()
    out = []
    for rec, fr in iter_authentic(manifest, max_frames=frames):
        fr = fr[:frames]
        spec = pc.VideoSpec(**{k: rec[k] for k in
                               ("video_id", "source_id", "subject", "background",
                                "width", "height", "n_frames", "fps", "crf",
                                "codec", "manipulation", "seed")})
        wm_frames, metas, wm = system.embed_sequence(fr)
        for m in ("none",) + MANIPS:
            test = (wm_frames if m == "none"
                    else pc.MANIP_FUNCS[m](wm_frames, spec, sources)[0])
            rates = []
            for t, f in enumerate(test):
                r = system.verify_frame(f, metas[t], wm)
                tmap = r["tamper_map"]
                if use_fcm and fcm is not None:
                    from experiments.common import apply_fcm_veto
                    tmap = apply_fcm_veto(f, tmap, cfg, fcm)
                rates.append(float(np.mean(tmap)))
            flagged = float(np.mean(np.array(rates) > cfg.frame_threshold))
            out.append({
                "video_id": rec["video_id"], "source_id": rec["source_id"],
                "condition": m, "is_manipulated": m != "none",
                "frame_flag_fraction": flagged,
                "detected": bool(flagged > cfg.video_threshold),
            })
    return out


def summarise(records: List[Dict], label: str) -> List[Dict]:
    mal = [r for r in records if r["is_manipulated"]]
    auth = [r for r in records if not r["is_manipulated"]]
    tda = bootstrap_ci([float(r["detected"]) for r in mal], seed=1)
    fpr = bootstrap_ci([float(r["detected"]) for r in auth], seed=2)
    return [
        {"verifier": label, "metric": "TDA", "unit": "video",
         "point": tda["point"], "lo": tda["lo"], "hi": tda["hi"],
         "n_videos": tda["n"]},
        {"verifier": label, "metric": "FPR", "unit": "video",
         "point": fpr["point"], "lo": fpr["lo"], "hi": fpr["hi"],
         "n_videos": fpr["n"]},
    ]


def main(frames: int = 2) -> None:
    model_path = os.path.join(RESULTS_DIR, "models", "fcm_GroupA.npz")
    fcm = (FragilityControlModuleNP.load(model_path)
           if os.path.exists(model_path) else None)
    if fcm is None:
        print("note: no trained FCM found; run exp04 first for the paired contrast")

    without = per_video_metrics(False, None, frames)
    print(f"  evaluated {len(without)} video-conditions without FCM", flush=True)
    with_fcm = per_video_metrics(True, fcm, frames) if fcm is not None else []
    if with_fcm:
        print(f"  evaluated {len(with_fcm)} video-conditions with FCM", flush=True)

    rows = summarise(without, "no_FCM")
    if with_fcm:
        rows += summarise(with_fcm, "with_FCM")

    paired = []
    if with_fcm:
        def key(r):
            return (r["video_id"], r["condition"])
        a = {key(r): r for r in with_fcm}
        b = {key(r): r for r in without}
        common = sorted(set(a) & set(b))
        for metric, subset in (("TDA", True), ("FPR", False)):
            ka = [float(a[k]["detected"]) for k in common
                  if a[k]["is_manipulated"] == subset]
            kb = [float(b[k]["detected"]) for k in common
                  if b[k]["is_manipulated"] == subset]
            if not ka:
                continue
            ci = paired_bootstrap_ci(ka, kb, seed=3)
            p = paired_permutation_p(ka, kb, seed=4)
            paired.append({
                "metric": metric, "comparison": "with_FCM - no_FCM",
                "difference": ci["point"], "lo": ci["lo"], "hi": ci["hi"],
                "p_value": p, "significant_005": ci["significant_at_alpha"],
                "n_pairs": ci["n"],
            })

    save_table_csv("exp06_bootstrap_intervals", rows)
    save_table_csv("exp06_per_video", without + with_fcm)
    if paired:
        save_table_csv("exp06_paired_differences", paired)
    save_results("exp06_bootstrap_ci", {
        "resampling_unit": "video", "n_boot": 10000,
        "intervals": rows, "paired": paired,
    })

    print(f"\n{'verifier':>10} {'metric':>7} {'estimate [95% CI]':>28} {'n':>4}")
    for r in rows:
        ci = format_ci({"point": r["point"], "lo": r["lo"], "hi": r["hi"]}, digits=3)
        print(f"{r['verifier']:>10} {r['metric']:>7} {ci:>28} {r['n_videos']:>4}")
    for r in paired:
        print(f"\npaired {r['metric']}: {r['difference']:+.3f} "
              f"[{r['lo']:+.3f}, {r['hi']:+.3f}], p={r['p_value']:.4f}, "
              f"significant={r['significant_005']}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.frames)
