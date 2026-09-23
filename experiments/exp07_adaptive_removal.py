"""Experiment 7 -- Reviewer 1, additional comment 9: adaptive removal attacks.

An informed adversary who knows a watermark is present will try to erase it
before editing. The submission reported six generic attacks; this script adds
an *adaptive* one -- a least-squares estimator trained on watermarked/clean
pairs from the attacker's own content, which is the strongest attack an
adversary without the key can mount -- and, crucially, reports what each attack
costs the adversary in output quality.

That second column is the point. An attack that raises BER by destroying the
picture has not defeated the system: it has produced a video that no longer
serves the forger's purpose. Attacks are therefore reported as (BER achieved,
PSNR sacrificed) pairs rather than BER alone.
"""
from __future__ import annotations

import os
import sys
from typing import Callable, Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, VeriMarkSystem, load_corpus,        # noqa: E402
                                iter_authentic, save_results, save_table_csv)
from src.utils.key_manager import compute_psnr                              # noqa: E402


def att_none(frames, **kw):
    return list(frames)


def att_gaussian_denoise(frames, sigma=5, **kw):
    import cv2
    return [cv2.GaussianBlur(f, (0, 0), sigma / 5.0) for f in frames]


def att_median(frames, k=5, **kw):
    import cv2
    return [cv2.medianBlur(f, k) for f in frames]


def att_hist_eq(frames, **kw):
    import cv2
    out = []
    for f in frames:
        ycc = cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb)
        ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])
        out.append(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB))
    return out


def att_crop_resize(frames, frac=0.10, **kw):
    import cv2
    out = []
    for f in frames:
        h, w = f.shape[:2]
        dy, dx = int(h * frac / 2), int(w * frac / 2)
        c = f[dy:h - dy, dx:w - dx]
        out.append(cv2.resize(c, (w, h), interpolation=cv2.INTER_CUBIC))
    return out


def att_wavelet_shrink(frames, thresh=8.0, **kw):
    """Soft-threshold the sub-bands the watermark is known to occupy."""
    import pywt
    from experiments.common import rgb_to_y
    out = []
    for f in frames:
        Y = rgb_to_y(f)
        c = pywt.wavedec2(Y, "db2", level=3)
        LH, HL, HH = c[-2]
        sh = lambda a: np.sign(a) * np.maximum(np.abs(a) - thresh, 0)
        c[-2] = (sh(LH), sh(HL), HH)
        Y2 = pywt.waverec2(c, "db2")[:Y.shape[0], :Y.shape[1]]
        out.append(np.clip(f.astype(np.float64) + (Y2 - Y)[:, :, None],
                           0, 255).astype(np.uint8))
    return out


def att_adaptive_estimator(frames, clean=None, watermarked=None, **kw):
    """Adaptive attack: learn the watermark residual from the adversary's pairs.

    The adversary holds their own (clean, watermarked) pairs -- obtainable by
    watermarking content they own with a camera in their possession -- and fits
    a local linear predictor of the residual from the watermarked frame's
    wavelet coefficients, then subtracts the prediction. This is the strongest
    key-free removal we can construct.
    """
    import pywt
    from experiments.common import rgb_to_y
    if clean is None or watermarked is None:
        return list(frames)

    # Fit on the adversary's pairs, in the sub-band domain
    feats, targets = [], []
    for c_f, w_f in zip(clean, watermarked):
        Yc, Yw = rgb_to_y(c_f), rgb_to_y(w_f)
        cc = pywt.wavedec2(Yw, "db2", level=3)[-2][0]
        rr = (pywt.wavedec2(Yw, "db2", level=3)[-2][0]
              - pywt.wavedec2(Yc, "db2", level=3)[-2][0])
        feats.append(cc.flatten())
        targets.append(rr.flatten())
    X = np.concatenate(feats)[:, None]
    t = np.concatenate(targets)
    X = np.hstack([X, np.sign(X), np.ones_like(X)])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)

    out = []
    for f in frames:
        Y = rgb_to_y(f)
        c = pywt.wavedec2(Y, "db2", level=3)
        LH, HL, HH = c[-2]
        for band in (0, 1):
            b = (LH if band == 0 else HL)
            v = b.flatten()[:, None]
            V = np.hstack([v, np.sign(v), np.ones_like(v)])
            pred = (V @ coef).reshape(b.shape)
            if band == 0:
                LH = b - pred
            else:
                HL = b - pred
        c[-2] = (LH, HL, HH)
        Y2 = pywt.waverec2(c, "db2")[:Y.shape[0], :Y.shape[1]]
        out.append(np.clip(f.astype(np.float64) + (Y2 - Y)[:, :, None],
                           0, 255).astype(np.uint8))
    return out


ATTACKS: Dict[str, Callable] = {
    "none": att_none,
    "gaussian_denoise": att_gaussian_denoise,
    "median_5x5": att_median,
    "histogram_equalisation": att_hist_eq,
    "crop10_resize": att_crop_resize,
    "wavelet_shrinkage": att_wavelet_shrink,
    "adaptive_estimator": att_adaptive_estimator,
}


def main(n_sources: int = 4, frames: int = 3) -> None:
    cfg = Config()
    system = VeriMarkSystem(cfg)
    manifest = load_corpus()
    src_ids = sorted({v["source_id"] for v in manifest["videos"]})[:n_sources]

    per_video, agg = [], {k: {"ber": [], "psnr": [], "flag": []} for k in ATTACKS}

    for rec, fr in iter_authentic(manifest, source_ids=src_ids, max_frames=frames):
        fr = fr[:frames]
        wm_frames, metas, wm = system.embed_sequence(fr)
        for name, fn in ATTACKS.items():
            kw = {}
            if name == "adaptive_estimator":
                kw = {"clean": fr, "watermarked": wm_frames}
            attacked = fn(wm_frames, **kw)
            bers, flags = [], []
            for t, f in enumerate(attacked[:len(wm_frames)]):
                r = system.verify_frame(f, metas[t], wm)
                bers.append(r["ber_combined"])
                flags.append(float(np.mean(r["tamper_map"])))
            psnr = float(np.mean([compute_psnr(a, b)
                                  for a, b in zip(fr, attacked[:len(fr)])]))
            agg[name]["ber"].append(float(np.mean(bers)))
            agg[name]["psnr"].append(psnr)
            agg[name]["flag"].append(float(np.mean(flags)))
            per_video.append({"video_id": rec["video_id"], "attack": name,
                              "ber": float(np.mean(bers)), "output_psnr": psnr,
                              "block_flag_rate": float(np.mean(flags))})
        print(f"  processed {rec['source_id']}", flush=True)

    rows = []
    for name, a in agg.items():
        rows.append({
            "attack": name,
            "mean_ber": float(np.mean(a["ber"])),
            "output_psnr_db": float(np.mean(a["psnr"])),
            "block_flag_rate": float(np.mean(a["flag"])),
            "n_videos": len(a["ber"]),
        })

    save_table_csv("exp07_adaptive_removal", rows)
    save_table_csv("exp07_removal_per_video", per_video)
    save_results("exp07_adaptive_removal", {"attacks": rows,
                                            "per_video": per_video})

    print(f"\n{'attack':>24} {'BER':>8} {'output PSNR':>12} {'flag rate':>11}")
    for r in rows:
        print(f"{r['attack']:>24} {r['mean_ber']:>8.4f} "
              f"{r['output_psnr_db']:>12.2f} {r['block_flag_rate']:>11.4f}")
    print("\nAn attack only succeeds if it raises BER while keeping output PSNR "
          "high enough for the forgery to remain convincing.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=4)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.sources, a.frames)
