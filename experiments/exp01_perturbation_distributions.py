"""Experiment 1 -- Reviewer 2, comment 1.

The separation principle requires alpha to exceed benign singular-value
perturbations and fall below malicious ones. The submitted manuscript asserted
tail overlap without measuring it. This experiment measures the actual
distributions of |Delta sigma_1| induced by benign distribution operations and
by semantic manipulation, on real blocks of watermarked video, and reports
their overlap.

Outputs
  results/exp01_perturbation_distributions.json
  results/exp01_perturbation_summary.csv
  results/figs/exp01_perturbation_distributions.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pywt
from scipy.linalg import svd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, VeriMarkSystem, load_corpus,        # noqa: E402
                                iter_authentic, codec_distortion,
                                simple_distortion, save_results,
                                save_table_csv, rgb_to_y, RESULTS_DIR)
from src.data import public_corpus as pc                                    # noqa: E402
from src.fcm.model_numpy import roc_auc                                     # noqa: E402

BENIGN = {
    "h264_qp23": lambda: codec_distortion("libx264", 23),
    "h264_qp28": lambda: codec_distortion("libx264", 28),
    "h264_qp33": lambda: codec_distortion("libx264", 33),
    "h265_qp28": lambda: codec_distortion("libx265", 28),
    "blur_1.5": lambda: simple_distortion("blur", sigma=1.5),
    "awgn_35dB": lambda: simple_distortion("awgn", snr_db=35),
    "scale_0.75": lambda: simple_distortion("scale", factor=0.75),
}
MALICIOUS = ("swap", "texture", "inpaint")


def leading_singular_values(frame: np.ndarray, cfg: Config) -> np.ndarray:
    """sigma_1 of every LH2 block of a frame (batched)."""
    from src.utils.fast_svd import leading_singular_values as lsv
    Y = rgb_to_y(frame)
    LH2 = pywt.wavedec2(Y, cfg.wavelet, level=cfg.dwt_level)[-2][0]
    return lsv(LH2, cfg.block_size)


def overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int = 120) -> float:
    """Histogram intersection of two samples on a shared support."""
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    ha, edges = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    hb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=True)
    w = edges[1] - edges[0]
    return float(np.sum(np.minimum(ha, hb)) * w)


def main(n_sources: int = 6, max_frames: int = 4) -> None:
    cfg = Config()
    system = VeriMarkSystem(cfg)
    manifest = load_corpus()
    sources = pc._source_images()
    src_ids = sorted({v["source_id"] for v in manifest["videos"]})[:n_sources]

    benign_samples = {k: [] for k in BENIGN}
    malicious_samples = {k: [] for k in MALICIOUS}

    for rec, frames in iter_authentic(manifest, source_ids=src_ids,
                                      max_frames=max_frames):
        spec = pc.VideoSpec(**{k: rec[k] for k in
                               ("video_id", "source_id", "subject", "background",
                                "width", "height", "n_frames", "fps", "crf",
                                "codec", "manipulation", "seed")})
        wm_frames, _, _ = system.embed_sequence(frames)
        base = [leading_singular_values(f, cfg) for f in wm_frames]

        for name, factory in BENIGN.items():
            distorted = factory()(wm_frames)
            for t, f in enumerate(distorted[:len(base)]):
                d = np.abs(leading_singular_values(f, cfg) - base[t])
                benign_samples[name].append(d)

        for name in MALICIOUS:
            attacked, masks = pc.MANIP_FUNCS[name](wm_frames, spec, sources)
            for t, f in enumerate(attacked[:len(base)]):
                d = np.abs(leading_singular_values(f, cfg) - base[t])
                # Restrict to blocks actually inside the manipulated region
                m = masks[t]
                nr = int(np.sqrt(len(d) * m.shape[0] / max(m.shape[1], 1))) or 1
                import cv2
                grid_r = pywt.wavedec2(rgb_to_y(f), cfg.wavelet,
                                       level=cfg.dwt_level)[-2][0]
                gr, gc = grid_r.shape[0] // cfg.block_size, grid_r.shape[1] // cfg.block_size
                small = cv2.resize(m.astype(np.float32) / 255.0, (gc, gr),
                                   interpolation=cv2.INTER_AREA)
                sel = (small.flatten()[:len(d)] >= cfg.block_positive_frac)
                if sel.any():
                    malicious_samples[name].append(d[sel])
        print(f"  processed {rec['source_id']}", flush=True)

    benign = {k: np.concatenate(v) for k, v in benign_samples.items() if v}
    malicious = {k: np.concatenate(v) for k, v in malicious_samples.items() if v}
    all_benign = np.concatenate(list(benign.values()))
    all_malicious = np.concatenate(list(malicious.values()))

    rows = []
    for name, v in list(benign.items()) + list(malicious.items()):
        rows.append({
            "operation": name,
            "class": "benign" if name in benign else "malicious",
            "n_blocks": int(v.size),
            "mean_abs_dsigma": float(v.mean()),
            "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)),
            "std": float(v.std()),
        })

    y = np.concatenate([np.zeros(all_benign.size), np.ones(all_malicious.size)])
    score = np.concatenate([all_benign, all_malicious])
    sep_auc = roc_auc(y, score)

    summary = {
        "alpha": cfg.alpha,
        "n_benign_blocks": int(all_benign.size),
        "n_malicious_blocks": int(all_malicious.size),
        "benign_p95": float(np.percentile(all_benign, 95)),
        "benign_p99": float(np.percentile(all_benign, 99)),
        "malicious_p05": float(np.percentile(all_malicious, 5)),
        "malicious_median": float(np.median(all_malicious)),
        "overlap_coefficient": overlap_coefficient(all_benign, all_malicious),
        "separation_auc": sep_auc,
        "fraction_benign_above_alpha": float(np.mean(all_benign > cfg.alpha)),
        "fraction_malicious_above_alpha": float(np.mean(all_malicious > cfg.alpha)),
        "per_operation": rows,
    }

    save_results("exp01_perturbation_distributions", summary)
    save_table_csv("exp01_perturbation_summary", rows)
    _plot(benign, malicious, cfg, summary)

    print("\n--- Separation of benign vs malicious singular-value perturbation ---")
    print(f"  benign  p95 = {summary['benign_p95']:.4f}   p99 = {summary['benign_p99']:.4f}")
    print(f"  malicious median = {summary['malicious_median']:.4f}")
    print(f"  overlap coefficient = {summary['overlap_coefficient']:.4f}")
    print(f"  separation AUC      = {summary['separation_auc']:.4f}")
    print(f"  benign above alpha={cfg.alpha}: {summary['fraction_benign_above_alpha']*100:.1f}%")
    print(f"  malicious above alpha: {summary['fraction_malicious_above_alpha']*100:.1f}%")


def _plot(benign, malicious, cfg, summary) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    os.makedirs(os.path.join(RESULTS_DIR, "figs"), exist_ok=True)
    ab = np.concatenate(list(benign.values()))
    am = np.concatenate(list(malicious.values()))
    hi = float(np.percentile(np.concatenate([ab, am]), 99.5))
    bins = np.linspace(0, hi, 90)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(ab, bins=bins, alpha=0.6, density=True, label="benign", color="#2e6fdb")
    ax[0].hist(am, bins=bins, alpha=0.6, density=True, label="malicious", color="#d1495b")
    ax[0].axvline(cfg.alpha, color="k", ls="--", lw=1.2, label=rf"$\alpha$={cfg.alpha}")
    ax[0].set_xlabel(r"$|\Delta\sigma_1|$")
    ax[0].set_ylabel("density")
    ax[0].set_title("Pooled perturbation distributions")
    ax[0].legend(fontsize=8)

    names = list(benign.keys()) + list(malicious.keys())
    data = [benign[k] for k in benign] + [malicious[k] for k in malicious]
    bp = ax[1].boxplot(data, vert=True, showfliers=False, patch_artist=True)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#2e6fdb" if i < len(benign) else "#d1495b")
        patch.set_alpha(0.6)
    ax[1].axhline(cfg.alpha, color="k", ls="--", lw=1.2)
    ax[1].set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    ax[1].set_ylabel(r"$|\Delta\sigma_1|$")
    ax[1].set_title("By operation")
    fig.tight_layout()
    p = os.path.join(RESULTS_DIR, "figs", "exp01_perturbation_distributions.png")
    fig.savefig(p, dpi=150)
    print(f"[saved] {os.path.relpath(p)}")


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
    main(n_sources=a.sources, max_frames=a.frames)
