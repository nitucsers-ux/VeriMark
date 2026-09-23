"""Experiment 2 -- Reviewer 3 comment 4, Reviewer 1 additional comment 3.

Question: does the temporal hash chain survive the benign transcoding the rest
of the system is designed to tolerate? The submission asserted compatibility
without measuring it.

Two channels are compared under identical conditions:

  legacy  : 64-bit tag carried by sign modulation of HH1 coefficients, as in
            the original design.
  robust  : 64-bit tag carried by repetition-coded singular-value modulation of
            the HL2 sub-band (src/tchc/robust_channel.py), decoded by majority
            vote and verified by exact match.

Reported quantity is the *false chain-break rate*: the fraction of frames whose
recovered tag differs from the recomputed tag after a benign operation that
made no semantic change. A usable design needs this near zero.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pywt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, load_corpus, iter_authentic,          # noqa: E402
                                codec_distortion, simple_distortion,
                                save_results, save_table_csv, rgb_to_y)
from src.tchc.robust_channel import (RobustTemporalChain, embed_frame_tag,    # noqa: E402
                                     extract_frame_tag, effective_repetition,
                                     DEFAULT_TAG_BITS)
from src.utils.fast_svd import blockify                                       # noqa: E402
from src.security.tchc_security import tag_decode_failure                     # noqa: E402

CONDITIONS = [
    ("none", lambda: None),
    ("h264_qp23", lambda: codec_distortion("libx264", 23)),
    ("h264_qp28", lambda: codec_distortion("libx264", 28)),
    ("h264_qp33", lambda: codec_distortion("libx264", 33)),
    ("h265_qp28", lambda: codec_distortion("libx265", 28)),
    ("scale_0.75", lambda: simple_distortion("scale", factor=0.75)),
]


# --------------------------------------------------------------------------
# Legacy HH1 channel (the original design), reimplemented for comparison
# --------------------------------------------------------------------------

def legacy_embed(Y: np.ndarray, tag: np.ndarray, cfg: Config) -> np.ndarray:
    """Sign-modulate the first len(tag) HH1 coefficients."""
    c = pywt.wavedec2(Y, cfg.wavelet, level=cfg.dwt_level)
    HH1 = c[-1][2].copy()
    flat = HH1.flatten()
    n = min(len(tag), flat.size)
    for i in range(n):
        mag = abs(flat[i])
        # Ensure a non-zero magnitude so the sign is actually recoverable
        mag = max(mag, 1.0)
        flat[i] = mag if tag[i] == 1 else -mag
    c[-1] = (c[-1][0], c[-1][1], flat.reshape(HH1.shape))
    return pywt.waverec2(c, cfg.wavelet)[:Y.shape[0], :Y.shape[1]]


def legacy_extract(Y: np.ndarray, n_tag: int, cfg: Config) -> np.ndarray:
    c = pywt.wavedec2(Y, cfg.wavelet, level=cfg.dwt_level)
    flat = c[-1][2].flatten()
    n = min(n_tag, flat.size)
    return (flat[:n] > 0).astype(np.uint8)


def apply_luma(frame: np.ndarray, Y_old: np.ndarray, Y_new: np.ndarray) -> np.ndarray:
    out = frame.astype(np.float64) + (Y_new - Y_old)[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def main(n_sources: int = 5, max_frames: int = 8, alpha_tag: float = 20.0) -> None:
    cfg = Config()
    manifest = load_corpus()
    src_ids = sorted({v["source_id"] for v in manifest["videos"]})[:n_sources]
    key = b"verimark-tchc-publicbench-2026!!"[:32]

    per_video, rows = [], []
    agg = {name: {"legacy_breaks": 0, "legacy_frames": 0,
                  "robust_breaks": 0, "robust_frames": 0,
                  "robust_bit_errors": 0, "robust_bits": 0}
           for name, _ in CONDITIONS}

    for rec, frames in iter_authentic(manifest, source_ids=src_ids,
                                      max_frames=max_frames):
        frames = frames[:max_frames]
        Ys = [rgb_to_y(f) for f in frames]

        # Build the chain once; both channels carry the same tags
        chain = RobustTemporalChain(key, DEFAULT_TAG_BITS)
        tags = [chain.link(Y, frame_index=t)[1] for t, Y in enumerate(Ys)]

        # Embed both channels
        legacy_frames, robust_frames, refs_list = [], [], []
        for t, f in enumerate(frames):
            Yl = legacy_embed(Ys[t], tags[t], cfg)
            legacy_frames.append(apply_luma(f, Ys[t], Yl))
            Yr, refs = embed_frame_tag(Ys[t], tags[t], key, alpha=alpha_tag)
            robust_frames.append(apply_luma(f, Ys[t], Yr))
            refs_list.append(refs)

        n_slots = blockify(pywt.wavedec2(Ys[0], cfg.wavelet,
                                         level=cfg.dwt_level)[-2][1],
                           cfg.block_size)[0].shape[0]
        R = effective_repetition(n_slots, DEFAULT_TAG_BITS)

        for name, factory in CONDITIONS:
            dist = factory()
            lf = dist(legacy_frames) if dist else legacy_frames
            rf = dist(robust_frames) if dist else robust_frames

            lbreaks = rbreaks = rbit_err = 0
            for t in range(len(frames)):
                got_l = legacy_extract(rgb_to_y(lf[t]), DEFAULT_TAG_BITS, cfg)
                if not np.array_equal(got_l, tags[t].astype(np.uint8)):
                    lbreaks += 1
                got_r, _ = extract_frame_tag(rgb_to_y(rf[t]), refs_list[t], key)
                rbit_err += int(np.sum(got_r != tags[t].astype(np.uint8)))
                if not np.array_equal(got_r, tags[t].astype(np.uint8)):
                    rbreaks += 1

            a = agg[name]
            a["legacy_breaks"] += lbreaks
            a["legacy_frames"] += len(frames)
            a["robust_breaks"] += rbreaks
            a["robust_frames"] += len(frames)
            a["robust_bit_errors"] += rbit_err
            a["robust_bits"] += len(frames) * DEFAULT_TAG_BITS

            per_video.append({
                "video_id": rec["video_id"], "source_id": rec["source_id"],
                "resolution": f"{rec['width']}x{rec['height']}",
                "condition": name, "repetition": R,
                "legacy_break_rate": lbreaks / len(frames),
                "robust_break_rate": rbreaks / len(frames),
                "robust_tag_bit_error": rbit_err / (len(frames) * DEFAULT_TAG_BITS),
            })
        print(f"  processed {rec['source_id']} (R={R})", flush=True)

    for name, a in agg.items():
        rows.append({
            "condition": name,
            "legacy_false_break_rate": a["legacy_breaks"] / max(a["legacy_frames"], 1),
            "robust_false_break_rate": a["robust_breaks"] / max(a["robust_frames"], 1),
            "robust_tag_bit_error_rate": a["robust_bit_errors"] / max(a["robust_bits"], 1),
            "n_frames": a["legacy_frames"],
        })

    save_table_csv("exp02_tchc_transcode_per_video", per_video)
    save_table_csv("exp02_tchc_transcode", rows)
    save_results("exp02_tchc_transcode_stability", {
        "alpha_tag": alpha_tag, "tag_bits": DEFAULT_TAG_BITS,
        "conditions": rows, "per_video": per_video,
    })

    print(f"\n{'condition':>12} {'legacy break':>14} {'robust break':>14} {'robust bit err':>16}")
    for r in rows:
        print(f"{r['condition']:>12} {r['legacy_false_break_rate']:>14.3f} "
              f"{r['robust_false_break_rate']:>14.3f} {r['robust_tag_bit_error_rate']:>16.4f}")

    print("\nPredicted robust break rate from the analytic model "
          "(src.security.tchc_security):")
    for r in rows:
        ber = r["robust_tag_bit_error_rate"]
        print(f"  {r['condition']:>12}  measured={r['robust_false_break_rate']:.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=5)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--alpha-tag", type=float, default=20.0)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.sources, a.frames, a.alpha_tag)
