"""Experiment 8 -- Reviewer 3, comment 1.

The submission quoted ~48 bytes/frame of metadata while Algorithm 1 also stores
per-frame reference singular-value statistics. Those two statements are not
compatible: 48 bytes is exactly the size of one SHA-256 link (32 B) plus one
128-bit nonce (16 B), and accounts for none of the reference statistics.

This script counts the actual metadata produced by the reference implementation
at each resolution, so the manuscript can report a figure derived from the code
rather than an estimate.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import save_results, save_table_csv, Config  # noqa: E402

RESOLUTIONS = [("480p", 854, 480), ("720p", 1280, 720),
               ("1080p", 1920, 1080), ("4K", 3840, 2160)]

HASH_BYTES = 32       # SHA-256 chain link
NONCE_BYTES = 16      # 128-bit nonce
TCHC_BYTES = HASH_BYTES + NONCE_BYTES      # = 48, the figure quoted originally


def blocks_per_subband(w: int, h: int, cfg: Config) -> int:
    """Number of b x b blocks in one level-2 detail sub-band."""
    d = 2 ** (cfg.dwt_level - 1)          # level-2 sub-band is 1/4 of each side
    return (h // d // cfg.block_size) * (w // d // cfg.block_size)


def main() -> None:
    cfg = Config()
    rows = []
    for name, w, h in RESOLUTIONS:
        nb = blocks_per_subband(w, h, cfg)
        n_refs = 2 * nb                    # LH2 and HL2
        for prec_name, prec in (("float32", 4), ("float16", 2), ("int8", 1)):
            ref_bytes = n_refs * prec
            total = TCHC_BYTES + ref_bytes
            rows.append({
                "resolution": name,
                "width": w, "height": h,
                "blocks_per_subband": nb,
                "reference_values": n_refs,
                "ref_precision": prec_name,
                "tchc_bytes_per_frame": TCHC_BYTES,
                "ref_bytes_per_frame": ref_bytes,
                "total_bytes_per_frame": total,
                "mb_per_hour_30fps": total * 30 * 3600 / 1e6,
            })

    save_table_csv("exp08_metadata_overhead", rows)
    save_results("exp08_metadata_overhead", {
        "note": ("48 bytes/frame accounts only for the TCHC link and nonce. "
                 "Reference singular-value statistics dominate the true budget."),
        "tchc_bytes_per_frame": TCHC_BYTES,
        "rows": rows,
    })

    print(f"{'res':>6} {'blocks':>8} {'refs':>7} {'prec':>8} "
          f"{'B/frame':>10} {'MB/hour':>10}")
    for r in rows:
        print(f"{r['resolution']:>6} {r['blocks_per_subband']:>8} "
              f"{r['reference_values']:>7} {r['ref_precision']:>8} "
              f"{r['total_bytes_per_frame']:>10,} {r['mb_per_hour_30fps']:>10,.1f}")
    print(f"\nTCHC-only component: {TCHC_BYTES} bytes/frame "
          f"({TCHC_BYTES*30*3600/1e6:.1f} MB/hour at 30 fps)")


if __name__ == "__main__":
    main()
