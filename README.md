# VeriMark: Semi-Fragile DWT-SVD Video Watermarking

## Title

**VeriMark — Semi-Fragile DWT-SVD Video Watermarking for Proactive Deepfake Authentication and Real-Time Integrity Verification**

## Description

VeriMark embeds an imperceptible, semi-fragile watermark into video at the point of capture using a hybrid Discrete Wavelet Transform–Singular Value Decomposition (DWT-SVD) scheme. The watermark survives benign post-production (H.264/H.265 compression, scaling, colour correction) while fragmenting under semantically significant manipulations such as face-swapping, lip re-enactment, or temporal splicing. A Temporal Consistency Hash Chain (TCHC) links frames cryptographically so that frame insertion, deletion, and reordering are detected, and a learned Fragility Control Module (FCM) separates heavy compression from malicious editing at block level.

This repository contains the complete reference implementation, benchmark scripts, unit tests, a Colab reproduction notebook, and the LaTeX sources of the accompanying article:

> Nitu Yadav, Savita Sheoran, and Deepak Yadav.
> *Semi-Fragile DWT-SVD Video Watermarking for Proactive Deepfake Authentication and Real-Time Integrity Verification.*
> Submitted to **PeerJ Computer Science**, 2026 (under revision).

**Reproducibility:** see [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Every figure computed on the public benchmark can be regenerated with one command and no dataset downloads. Section 7 of that guide documents a known discrepancy between the released implementation and the codec-robustness figures of the original submission; the revised manuscript reports it as the principal open problem.

## Dataset Information

The paper evaluates VeriMark on three corpora. None of the third-party data is redistributed in this repository; obtain each dataset from its original source listed below.

| Dataset | Source (original) | Access | Contents used |
|---|---|---|---|
| FaceForensics++ (FF++) | <https://github.com/ondyari/FaceForensics> | Access request form required by the maintainers; download with the official `download_FaceForensics.py` script | 1,000 source videos + 4 manipulation types, c23/c40/raw compressions (~509,914 frames) |
| CelebDF-v2 | <https://github.com/yuezunli/celeb-deepfakeforensics> | Access request form linked in the repository | 590 real + 5,639 deepfake videos at 256×256 (~225,441 frames) |
| 4K-Broadcast (our contribution) | This repository (release upon publication) | Public, with a manifest of source URLs and licences for every clip | 200 Creative Commons broadcast videos at 3840×2160 with 6 manipulation types (~1,847,200 frames) |
| **VM-PublicBench** (our contribution) | Generated locally by `src/data/public_corpus.py` | **No download, no agreement** | 50 videos (10 sources × authentic + 4 manipulated derivatives) at 360p–720p, real H.264/H.265, pixel-accurate masks |

**VM-PublicBench** was added so that the algorithmic claims can be verified by anyone. It is synthesised from public-domain imagery bundled with scikit-image, encoded with real codecs, and manipulated with real operators — Poisson seamless cloning (identity swap), structure-preserving detail re-synthesis (texture), Telea inpainting (object removal) and frame substitution (temporal splice). It does not model deepfake *realism* and does not replace FF++ or CelebDF-v2 on that axis; it models watermark *behaviour*, which is what the algorithmic claims depend on. Generation is seeded, so a rebuild reproduces byte-identical files.

```bash
python -m src.data.public_corpus --root datasets/vm_publicbench --sources 10 --frames 32
```

The demo and unit tests require no dataset at all.

## Code Information

```
verimark/
├── src/
│   ├── embedding/dwt_svd_embedder.py     # RGB→YCbCr, 3-level db2 DWT, block SVD on
│   │                                     #   LH2/HL2, σ′ = σ + αw, inverse transforms
│   ├── extraction/watermark_extractor.py # reference extractor, BER, tamper maps
│   ├── extraction/spatial_detector.py    # pooled Hamming statistic τ_k (L = 18 bits/decision)
│   ├── tchc/hash_chain.py                # original chain (HH1 carrier)
│   ├── tchc/robust_channel.py            # repetition-coded, interleaved tag channel
│   ├── security/tchc_security.py         # five-layer security accounting; truncation bounds
│   ├── fcm/model.py                      # FCM, PyTorch reference (GPU)
│   ├── fcm/model_numpy.py                # FCM, dependency-free NumPy (gradient-checked)
│   ├── hybrid/reactive_detector.py       # reactive CNN branch over residual patches
│   ├── hybrid/fusion.py                  # provenance-aware fusion of the two branches
│   ├── image_mode.py                     # single-image watermarking + keyed attestation
│   ├── stats/bootstrap.py                # video-level BCa / paired bootstrap, permutation test
│   ├── data/public_corpus.py             # VM-PublicBench builder (real codecs, real manipulations)
│   └── utils/{key_manager,fast_svd}.py   # HMAC-DRBG keys, metrics, batched block SVD
├── experiments/
│   ├── exp00_robustness_diagnosis.py     # stage-by-stage reproduction audit
│   ├── exp01_perturbation_distributions.py  # benign vs malicious Δσ₁ statistics (R2.1)
│   ├── exp02_tchc_transcode_stability.py    # false chain-break rate under codecs (R3.4)
│   ├── exp03_composite_temporal_attacks.py  # elementary + composite attacks (R2.3)
│   ├── exp04_fcm_cross_dataset.py           # train/test source matrix (R2.2)
│   ├── exp05_unseen_manipulation.py         # held-out family protocol (R3.5)
│   ├── exp06_bootstrap_ci.py                # video-level intervals (R1.3, R3.6)
│   ├── exp07_adaptive_removal.py            # removal attacks incl. adaptive (R1.4.9)
│   ├── exp08_metadata_overhead.py           # metadata accounting (R3.1)
│   ├── exp10_ablation_fixed_hparams.py      # ablation at fixed hyperparameters (R1.4.8)
│   ├── exp11_hybrid_fusion.py               # hybrid verification + split-leakage check
│   ├── common.py                            # shared harness, metric/unit definitions
│   └── run_all.py                           # runs the whole suite
├── scripts/
│   ├── demo.py, benchmark_robustness.py, train_fcm.py
│   ├── prepare_external_corpus.py        # index an FF++/CelebDF tree into the manifest schema
│   └── md_to_docx.py                     # Word copies of the Markdown documents
├── tests/                                # pytest unit tests (30 tests)
├── notebooks/VeriMark_Colab.ipynb        # Colab reproduction
├── paper/                                # LaTeX sources (PeerJ wlpeerj class) + references.bib
└── results/                              # JSON/CSV outputs, figures, trained models
```

All core algorithms (embedding, extraction, TCHC, statistics) are pure NumPy/SciPy/PyWavelets. PyTorch is optional and needed only for the GPU FCM path.

## Usage Instructions

Clone and install:

```bash
git clone https://github.com/nitucsers-ux/VeriMark.git
cd VeriMark
pip install -r requirements.txt
```

Minimal example (embed a watermark into a frame, then verify it):

```python
import numpy as np
from src.embedding.dwt_svd_embedder import DWTSVDEmbedder
from src.extraction.watermark_extractor import WatermarkExtractor
from src.utils.key_manager import KeyManager, compute_psnr

embedder = DWTSVDEmbedder(alpha=0.15, block_size=8, wavelet='db2', dwt_level=3)
km = KeyManager.from_passphrase('my-secret-key')

frame = np.random.randint(0, 255, (480, 854, 3), dtype=np.uint8)  # or a real video frame
watermark = km.generate_watermark((480 // 4 // 8) * (854 // 4 // 8))

wm_frame, meta = embedder.embed_frame(frame, watermark)
print('PSNR:', compute_psnr(frame, wm_frame))          # expect > 40 dB

result = WatermarkExtractor().extract_frame(wm_frame, meta, watermark)
print('BER:', result['ber_combined'], '| tampered:', result['is_tampered'])
```

Run the demo, benchmarks, and tests:

```bash
python scripts/demo.py                    # embed → verify → tamper → detect, incl. TCHC attacks
python scripts/benchmark_robustness.py    # BER under benign distortions
python scripts/train_fcm.py               # train the FCM (synthetic pairs; see paper §3.6 for full setup)
pytest tests/                             # unit tests
python experiments/run_all.py             # full reviewer-response experiment suite
python -m src.image_mode                  # single-image watermarking demo
python -m src.security.tchc_security      # security accounting tables
python scripts/md_to_docx.py README.md    # Word (.docx) copies of the Markdown docs
```

Word versions of this README, `REPRODUCIBILITY.md` and the reviewer response are generated by `scripts/md_to_docx.py`, which post-processes pandoc's output to give tables explicit column widths (pandoc emits zero-width grids for Markdown pipe tables, which some Word/LibreOffice versions render with collapsed columns). The Markdown files remain the canonical versions in this repository.

Reproduce the paper's experiments on Google Colab (free T4 tier, ~20–40 min): open `notebooks/VeriMark_Colab.ipynb`, set *Runtime → Change runtime type → GPU*, and run all cells. The notebook reproduces imperceptibility (PSNR/SSIM), robustness (BER), tamper detection (TDA/FPR/FNR), TCHC temporal-attack detection (CVR), and FCM training, and documents how to plug in FF++/CelebDF-v2 once access is granted.

To compile the paper:

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Requirements

Python ≥ 3.9. Dependencies (see `requirements.txt` for versions):

- numpy, scipy, PyWavelets — core embedding/extraction/TCHC
- opencv-python-headless, scikit-image — video I/O, distortions, metrics
- torch — *optional*, GPU Fragility Control Module only (`src/fcm/model_numpy.py` needs no torch)
- ffmpeg with libx264/libx265 — real codec experiments and corpus generation
- matplotlib, pandas, tqdm — benchmarks and reporting
- cryptography, pyyaml — key handling and configuration
- pytest — tests

GPU is optional for the demo and tests. Full-scale benchmarks were run on an NVIDIA RTX 4090 (24 GB, CUDA 12.2); the Colab notebook runs on a free T4.

## Methodology

The pipeline implemented here follows Section 3 of the paper:

1. **Colour conversion.** Each RGB frame is converted to YCbCr; only luminance Y is watermarked.
2. **Wavelet decomposition.** A 3-level 2-D DWT (Daubechies-2) splits Y into sub-bands.
3. **Semi-fragile embedding.** The LH2/HL2 sub-bands are partitioned into 8×8 blocks; each block's leading singular value is modulated by σ′ = σ + αw with α = 0.15 and w ∈ {−1,+1} generated from a 256-bit key via HMAC-DRBG.
4. **Temporal layer.** For each frame, a chain link h_t = HMAC-SHA256(K, h_{t−1} ‖ pHash(Y_t) ‖ t ‖ nonce_t) is computed and its leading 64 bits form the embedded tag. The original carrier modulated HH1 coefficient signs; `src/tchc/robust_channel.py` adds a repetition-coded, key-interleaved carrier in a reserved sub-band that permits exact-match verification. Security of the truncated tag is accounted for in `src/security/tchc_security.py` (2^32 against a birthday attack, not 2^128).
5. **Verification.** Extraction recomputes block SVDs against stored reference singular values, producing per-block tamper scores and a frame BER; the FCM classifies suspicious blocks as benign-compression vs. malicious-edit; the ChainVerifier recomputes the hash chain to expose insertion, deletion, or reordering.

Evaluation metrics: PSNR/SSIM (imperceptibility), BER (robustness), TDA/FPR/FNR (tamper detection), CVR (temporal integrity). Distortion grids and protocol details are in Section 4 of the paper.

## Citations

If you use this code or the 4K-Broadcast dataset, please cite:

```bibtex
@article{yadav2026verimark,
  title   = {Semi-Fragile DWT-SVD Video Watermarking for Proactive Deepfake
             Prevention and Real-Time Integrity Verification},
  author  = {Yadav, Nitu and Sheoran, Savita and Yadav, Deepak},
  journal = {PeerJ Computer Science},
  year    = {2026},
  note    = {Under review}
}
```

Third-party datasets should be cited via their original publications: FaceForensics++ (Rössler et al., ICCV 2019) and Celeb-DF (Li et al., CVPR 2020).

## License & Contribution Guidelines

Code and documentation are released under the **MIT License** (see [LICENSE](LICENSE)).

Contributions are welcome. Please open a GitHub issue describing the bug or proposed change before submitting a pull request; run `pytest tests/` and keep new code within the existing module layout. By contributing you agree that your contribution is licensed under the same MIT terms.

**Contact:** Nitu Yadav (corresponding author) — nitu.cse.rs@igu.ac.in
