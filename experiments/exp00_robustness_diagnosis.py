"""Experiment 0 -- reproduction audit of the core robustness claim.

This script exists because an independent re-run of the reference
implementation could not reproduce the submitted robustness figures, and the
revision needs the discrepancy documented rather than asserted.

It isolates the extraction channel stage by stage so the point of failure is
identifiable:

  A. float, single sub-band      -- algebra only, no quantisation
  B. + uint8 quantisation        -- the cost of writing an 8-bit frame
  C. + both sub-bands embedded   -- cross-talk between LH2 and HL2
  D. + full colour round trip    -- YCbCr -> RGB -> clip -> YCbCr
  E. + real H.264 at QP 23/28/33 -- the operating points claimed in the paper

Reported quantity at each stage is the *sign-match rate*: the fraction of
blocks whose recovered watermark bit equals the embedded bit. Bit error rate is
1 - sign-match.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pywt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.common import (Config, VeriMarkSystem, load_corpus,        # noqa: E402
                                iter_authentic, codec_distortion,
                                save_results, save_table_csv, rgb_to_y)
from src.utils.fast_svd import leading_singular_values, modulate_leading    # noqa: E402
from src.utils.key_manager import KeyManager, compute_psnr                  # noqa: E402


def sign_match(sigma: np.ndarray, refs: np.ndarray, bits: np.ndarray) -> float:
    n = min(len(sigma), len(refs), len(bits))
    return float(np.mean(np.sign(sigma[:n] - refs[:n]) == bits[:n]))


def stage_analysis(Y: np.ndarray, frame: np.ndarray, alpha: float,
                   cfg: Config, bits: np.ndarray) -> dict:
    """Stages A-D on a single frame."""
    out = {}
    c = pywt.wavedec2(Y, cfg.wavelet, level=cfg.dwt_level)
    LH, HL, HH = c[-2]

    # A: float, LH2 only
    LHm, refs = modulate_leading(LH, bits, alpha, cfg.block_size)
    c_a = [x for x in c]
    c_a[-2] = (LHm, HL, HH)
    Y_a = pywt.waverec2(c_a, cfg.wavelet)[:Y.shape[0], :Y.shape[1]]
    s_a = leading_singular_values(
        pywt.wavedec2(Y_a, cfg.wavelet, level=cfg.dwt_level)[-2][0], cfg.block_size)
    out["A_float_single_subband"] = sign_match(s_a, refs, bits)

    # B: + uint8 quantisation of the luminance plane
    Y_b = np.clip(np.round(Y_a), 0, 255)
    s_b = leading_singular_values(
        pywt.wavedec2(Y_b, cfg.wavelet, level=cfg.dwt_level)[-2][0], cfg.block_size)
    out["B_uint8_quantised"] = sign_match(s_b, refs, bits)

    # C: + HL2 also carrying the same watermark (as the reference embedder does)
    HLm, refs_hl = modulate_leading(HL, bits, alpha, cfg.block_size)
    c_c = [x for x in c]
    c_c[-2] = (LHm, HLm, HH)
    Y_c = np.clip(np.round(pywt.waverec2(c_c, cfg.wavelet)[:Y.shape[0], :Y.shape[1]]), 0, 255)
    s_c = leading_singular_values(
        pywt.wavedec2(Y_c, cfg.wavelet, level=cfg.dwt_level)[-2][0], cfg.block_size)
    out["C_both_subbands"] = sign_match(s_c, refs, bits)
    return out


def main(n_sources: int = 3, max_frames: int = 3,
         alphas=(0.15, 8.0, 20.0, 45.0)) -> None:
    cfg = Config()
    manifest = load_corpus()
    src_ids = sorted({v["source_id"] for v in manifest["videos"]})[:n_sources]
    rows = []

    for alpha in alphas:
        acc = {}
        sysm = VeriMarkSystem(Config(alpha=alpha))
        psnr_acc, d_acc = [], {23: [], 28: [], 33: []}

        for rec, frames in iter_authentic(manifest, source_ids=src_ids,
                                          max_frames=max_frames):
            frames = frames[:max_frames]
            Y = rgb_to_y(frames[0])
            LH = pywt.wavedec2(Y, cfg.wavelet, level=cfg.dwt_level)[-2][0]
            nb = (LH.shape[0] // cfg.block_size) * (LH.shape[1] // cfg.block_size)
            km = KeyManager.from_passphrase(cfg.passphrase)
            bits = km.generate_watermark(nb)

            st = stage_analysis(Y, frames[0], alpha, cfg, bits)
            for k, v in st.items():
                acc.setdefault(k, []).append(v)

            # D + E: the full pipeline through the public API
            wm_frames, metas, wm = sysm.embed_sequence(frames)
            psnr_acc.append(np.mean([compute_psnr(a, b)
                                     for a, b in zip(frames, wm_frames)]))
            r0 = sysm.verify_frame(wm_frames[0], metas[0], wm)
            acc.setdefault("D_full_pipeline", []).append(1.0 - r0["ber_combined"])
            for qp in (23, 28, 33):
                dec = codec_distortion("libx264", qp)(wm_frames)
                b = np.mean([sysm.verify_frame(f, metas[t], wm)["ber_combined"]
                             for t, f in enumerate(dec)])
                d_acc[qp].append(1.0 - b)

        row = {"alpha": alpha, "psnr": float(np.mean(psnr_acc))}
        for k, v in acc.items():
            row[k] = float(np.mean(v))
        for qp in (23, 28, 33):
            row[f"E_h264_qp{qp}"] = float(np.mean(d_acc[qp]))
        rows.append(row)
        print(f"  alpha={alpha}: done", flush=True)

    save_table_csv("exp00_robustness_diagnosis", rows)
    save_results("exp00_robustness_diagnosis", {
        "description": "Sign-match rate (1 - BER) by pipeline stage.",
        "rows": rows,
    })

    keys = ["A_float_single_subband", "B_uint8_quantised", "C_both_subbands",
            "D_full_pipeline", "E_h264_qp23", "E_h264_qp28", "E_h264_qp33"]
    print(f"\n{'alpha':>7} {'PSNR':>7}" + "".join(f"{k.split('_')[0]:>8}" for k in keys))
    for r in rows:
        print(f"{r['alpha']:>7.2f} {r['psnr']:>7.2f}"
              + "".join(f"{r.get(k, float('nan')):>8.3f}" for k in keys))
    print("\nColumns are sign-match rates; BER = 1 - value.")
    print("A float algebra | B +uint8 | C +both sub-bands | D full pipeline "
          "| E real H.264")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=3)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--corpus-root", default=None,
                    help="corpus manifest directory "
                         "(default: the bundled public benchmark)")
    a = ap.parse_args()
    from experiments.common import set_corpus_root
    set_corpus_root(a.corpus_root)
    main(a.sources, a.frames)
