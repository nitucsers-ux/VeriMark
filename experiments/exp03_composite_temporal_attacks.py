"""Experiment 3 -- Reviewer 2, comment 3.

The submission evaluated only four elementary temporal attacks (single-frame
insertion, single-frame deletion, five-frame reordering, 1.5x speed change).
This script adds composite attacks -- consecutive multi-frame deletion, batch
insertion, and speed change combined with reordering -- and reports the chain
verification rate (CVR) for each.

Transport mode
--------------
Tags are carried in the side channel (a C2PA manifest or SEI NAL unit) rather
than embedded in the watermark. This isolates the temporal logic from the
watermark channel, whose codec robustness is characterised separately in
exp00/exp02. The CVR reported here is therefore a property of the hash-chain
construction, which is the quantity Reviewer 2 asked about.

Metric
------
CVR = fraction of attacked sequences in which at least one chain link fails to
verify, i.e. the attack is detected. Also reported is the localisation error:
the distance between the first detected break and the true attack position.
"""
from __future__ import annotations

import os
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, load_corpus, iter_authentic,        # noqa: E402
                                save_results, save_table_csv, rgb_to_y)
from src.tchc.robust_channel import RobustTemporalChain, DEFAULT_TAG_BITS   # noqa: E402

KEY = b"verimark-tchc-publicbench-2026!!"[:32]


# --------------------------------------------------------------------------
# Attack definitions. Each returns (attacked_luminances, attacked_indices,
# true_attack_position). `attacked_indices` records, for each output frame,
# which original frame index the verifier will believe it is.
# --------------------------------------------------------------------------

def att_insert_single(Ys, rng):
    n = len(Ys)
    p = n // 2
    out = Ys[:p] + [Ys[max(0, p - 3)]] + Ys[p:]
    return out[:n], p


def att_insert_batch(Ys, rng, k=4):
    n = len(Ys)
    p = n // 3
    donor = [Ys[max(0, p - 5 + i)] for i in range(k)]
    out = Ys[:p] + donor + Ys[p:]
    return out[:n], p


def att_delete_single(Ys, rng):
    n = len(Ys)
    p = n // 2
    out = Ys[:p] + Ys[p + 1:]
    return out, p


def att_delete_consecutive(Ys, rng, k=5):
    n = len(Ys)
    p = n // 3
    out = Ys[:p] + Ys[p + k:]
    return out, p


def att_reorder(Ys, rng, k=5):
    n = len(Ys)
    p = n // 3
    out = list(Ys)
    seg = out[p:p + k][::-1]
    out[p:p + k] = seg
    return out, p


def att_speed_1_5(Ys, rng):
    """Drop every third frame, emulating a 1.5x speed change."""
    out = [Y for i, Y in enumerate(Ys) if i % 3 != 2]
    return out, 2


def att_speed_plus_reorder(Ys, rng, k=4):
    out, _ = att_speed_1_5(Ys, rng)
    p = len(out) // 3
    seg = out[p:p + k][::-1]
    out[p:p + k] = seg
    return out, min(2, p)


def att_delete_plus_insert(Ys, rng, k=3):
    n = len(Ys)
    p = n // 4
    out = Ys[:p] + Ys[p + k:]           # delete k
    q = len(out) // 2
    out = out[:q] + [out[max(0, q - 4)]] * 2 + out[q:]   # insert 2 elsewhere
    return out[:n], p


ATTACKS: Dict[str, Tuple[Callable, str]] = {
    "insert_1frame": (att_insert_single, "elementary"),
    "delete_1frame": (att_delete_single, "elementary"),
    "reorder_5frames": (att_reorder, "elementary"),
    "speed_1.5x": (att_speed_1_5, "elementary"),
    "insert_batch_4": (att_insert_batch, "composite"),
    "delete_consecutive_5": (att_delete_consecutive, "composite"),
    "speed_plus_reorder": (att_speed_plus_reorder, "composite"),
    "delete_plus_insert": (att_delete_plus_insert, "composite"),
}


def verify_sequence(Ys: List[np.ndarray], reference_tags: List[np.ndarray],
                    tag_bits: int = DEFAULT_TAG_BITS) -> List[int]:
    """Recompute the chain over `Ys` and return the indices that fail.

    The verifier walks position t = 0, 1, ... and compares the tag it recomputes
    against the tag the manifest recorded for position t. Because each link
    binds the previous link, the frame index and the frame content, any
    insertion, deletion or reordering desynchronises the chain from that point
    onward.
    """
    chain = RobustTemporalChain(KEY, tag_bits)
    breaks = []
    for t, Y in enumerate(Ys):
        if t >= len(reference_tags):
            breaks.append(t)
            continue
        _, tag, _ = chain.link(Y, frame_index=t)
        if not np.array_equal(tag.astype(np.uint8),
                              reference_tags[t].astype(np.uint8)):
            breaks.append(t)
    return breaks


def main(n_sources: int = 8, max_frames: int = 24) -> None:
    cfg = Config()
    manifest = load_corpus()
    src_ids = sorted({v["source_id"] for v in manifest["videos"]})[:n_sources]
    rng = np.random.default_rng(cfg.seed)

    per_video, agg = [], {k: {"detected": 0, "total": 0, "loc_err": []}
                          for k in ATTACKS}
    authentic_false_breaks = {"breaks": 0, "frames": 0}

    for rec, frames in iter_authentic(manifest, source_ids=src_ids,
                                      max_frames=max_frames):
        Ys = [rgb_to_y(f) for f in frames[:max_frames]]
        chain = RobustTemporalChain(KEY, DEFAULT_TAG_BITS)
        tags = [chain.link(Y, frame_index=t)[1] for t, Y in enumerate(Ys)]

        # Control: the unmodified sequence must verify cleanly
        cb = verify_sequence(Ys, tags)
        authentic_false_breaks["breaks"] += len(cb)
        authentic_false_breaks["frames"] += len(Ys)

        for name, (fn, kind) in ATTACKS.items():
            attacked, pos = fn(Ys, rng)
            breaks = verify_sequence(attacked, tags)
            detected = len(breaks) > 0
            agg[name]["detected"] += int(detected)
            agg[name]["total"] += 1
            if detected:
                agg[name]["loc_err"].append(abs(breaks[0] - pos))
            per_video.append({
                "video_id": rec["video_id"], "attack": name, "class": kind,
                "detected": detected, "n_breaks": len(breaks),
                "first_break": breaks[0] if breaks else -1,
                "true_position": pos,
                "localisation_error": (abs(breaks[0] - pos) if breaks else None),
            })
        print(f"  processed {rec['source_id']}", flush=True)

    rows = []
    for name, (fn, kind) in ATTACKS.items():
        a = agg[name]
        rows.append({
            "attack": name, "class": kind,
            "CVR_percent": 100.0 * a["detected"] / max(a["total"], 1),
            "n_sequences": a["total"],
            "mean_localisation_error_frames": (float(np.mean(a["loc_err"]))
                                               if a["loc_err"] else float("nan")),
        })

    fb = authentic_false_breaks
    summary = {
        "tag_bits": DEFAULT_TAG_BITS,
        "transport": "side-channel manifest (tags not embedded)",
        "authentic_false_break_rate": fb["breaks"] / max(fb["frames"], 1),
        "authentic_frames_checked": fb["frames"],
        "attacks": rows,
    }
    save_table_csv("exp03_composite_temporal_attacks", rows)
    save_table_csv("exp03_composite_per_video", per_video)
    save_results("exp03_composite_temporal_attacks", summary)

    print(f"\n{'attack':>22} {'class':>11} {'CVR %':>8} {'loc err':>9}")
    for r in rows:
        print(f"{r['attack']:>22} {r['class']:>11} {r['CVR_percent']:>8.1f} "
              f"{r['mean_localisation_error_frames']:>9.2f}")
    print(f"\nAuthentic-sequence false break rate: "
          f"{summary['authentic_false_break_rate']*100:.3f}% "
          f"over {fb['frames']} frames")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=8)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.sources, a.frames)
