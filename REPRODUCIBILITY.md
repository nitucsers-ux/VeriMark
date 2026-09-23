# Reproducibility guide

Every figure in the revised manuscript that was computed on the public corpus can be regenerated from a clean checkout with the commands below. No dataset downloads and no access agreements are required for those; the FaceForensics++ and CelebDF-v2 experiments additionally need the corresponding access agreements and are marked accordingly.

## 1. Environment

```bash
git clone https://github.com/nitucsers-ux/VeriMark.git
cd VeriMark
pip install -r requirements.txt
```

Python ≥ 3.9 and `ffmpeg` with `libx264` and `libx265` are required (`ffmpeg -encoders | grep libx26`). The core library needs only NumPy, SciPy, PyWavelets and OpenCV.

**PyTorch is optional.** `src/fcm/model.py` is the GPU reference implementation described in the paper. All published public-corpus results use `src/fcm/model_numpy.py`, a dependency-free NumPy reimplementation whose gradients are verified against finite differences to 5 × 10⁻⁹ (`tests/test_revision_modules.py`). If you do want the PyTorch path on a CPU-only machine, install the CPU wheel explicitly, since the default PyPI wheel is CUDA-linked:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 2. Build the public benchmark corpus

```bash
python -m src.data.public_corpus --root datasets/vm_publicbench --sources 10 --frames 32
```

Takes a few minutes and writes 50 videos (10 sources × authentic + 4 manipulated derivatives), per-frame ground-truth masks, and `manifest.json` carrying a SHA-256 prefix for every file. The build is seeded and resumable: rerunning skips files that already exist, and a full rebuild from the same seed produces byte-identical output. Verify with:

```bash
python -c "
from src.data.public_corpus import load_manifest
m = load_manifest('datasets/vm_publicbench')
print(len(m['videos']), 'videos, seed', m['seed'])
print(m['videos'][0]['sha256_16'])"
```

## 3. Regenerate each manuscript table

| Manuscript item | Command | Runtime |
|---|---|---|
| Table 3 — truncation security | `python -m src.security.tchc_security` | < 1 s |
| Table 14, Figure 8 — perturbation distributions | `python experiments/exp01_perturbation_distributions.py --sources 4 --frames 3` | ~3 min |
| Table 15 — chain stability under transcoding | `python experiments/exp02_tchc_transcode_stability.py --sources 5 --frames 8` | ~5 min |
| Table 16 — composite temporal attacks | `python experiments/exp03_composite_temporal_attacks.py --sources 10 --frames 24` | ~1 min |
| Table 17 — reproduction audit | `python experiments/exp00_robustness_diagnosis.py --sources 2 --frames 2` | ~5 min |
| FCM cross-source matrix (repository only) | `python experiments/exp04_fcm_cross_dataset.py --frames 2` | ~3 min |
| Table 19 — metadata overhead | `python experiments/exp08_metadata_overhead.py` | < 1 s |
| Held-out family (R3.5 protocol) | `python experiments/exp05_unseen_manipulation.py --holdout texture` | ~2 min |
| Video-level intervals (R1.3, R3.6) | `python experiments/exp06_bootstrap_ci.py --frames 2` | ~2 min |
| Removal attacks incl. adaptive (R1.4.9) | `python experiments/exp07_adaptive_removal.py --sources 4 --frames 2` | ~2 min |
| Fixed-hyperparameter ablation (R1.4.8) | `python experiments/exp10_ablation_fixed_hparams.py --sources 6 --frames 2` | ~3 min |
| Hybrid fusion + split check | `python experiments/exp11_hybrid_fusion.py --frames 2 --epochs 10` | ~3 min |

Or run everything:

```bash
python experiments/run_all.py
```

Outputs land in `results/` as JSON (full record), CSV (tables), and `results/figs/` (figures). **Every experiment that measures per-video quantities also writes a `*_per_video.csv`** (exp02, exp03, exp06, exp07, exp10, exp11), so the confidence intervals can be recomputed without rerunning the pipeline. The remaining experiments report block-level statistics, model matrices or analytic quantities, for which a per-video breakdown is not defined.

## 4. Seeds and determinism

| Quantity | Value | Where |
|---|---|---|
| Corpus generation | `20260915` | `manifest.json` |
| Split assignment | `7` | `video_level_splits(seed=7)` |
| FCM / detector init | `0` | `FragilityControlModuleNP(seed=0)` |
| Bootstrap | `1`–`4` | per call site |
| Watermark key | `"verimark-publicbench-2026"` | `Config.passphrase` |

All randomness uses `numpy.random.default_rng` with explicit seeds; no global state is relied on. Trained model weights are committed to `results/models/` so the evaluation can be rerun without retraining.

## 5. Experiments requiring access-controlled datasets

These need FaceForensics++ and/or CelebDF-v2. Request access first:

- FaceForensics++ — <https://github.com/ondyari/FaceForensics> (form; then `download_FaceForensics.py`)
- CelebDF-v2 — <https://github.com/yuezunli/celeb-deepfakeforensics> (form)

Then point the experiments at the prepared corpus. Each script takes `--corpus-root`, and expects the same manifest schema the public builder emits; `scripts/prepare_external_corpus.py` converts a downloaded FF++/CelebDF tree into that schema.

```bash
# FCM cross-dataset matrix over the three real corpora (R2.2)
python experiments/exp04_fcm_cross_dataset.py --corpus-root datasets/ffpp --frames 8

# NeuralTextures held out from FCM training (R3.5)
python experiments/exp05_unseen_manipulation.py --corpus-root datasets/ffpp \
    --holdout neuraltextures --frames 8

# Paired VeriMark - FaceSigns intervals from per-video outputs (R3.6)
python experiments/exp06_bootstrap_ci.py --corpus-root datasets/ffpp \
    --baseline-csv results/facesigns_per_video.csv
```

## 6. Tests

```bash
pytest tests/ -q
```

30 tests covering the watermark round trip, tamper detection, TCHC attack detection, FCM gradient correctness against finite differences, batched-SVD equivalence with the reference loop, bootstrap coverage, and the security arithmetic quoted in the manuscript.

## 7. Known reproduction discrepancy

Running `exp00` reproduces the finding reported in Section 5.11 of the manuscript: after real H.264 encoding, the embedded channel's bit error rate lies between 0.14 and 0.37 depending on embedding strength, against the 0.024 reported in the original submission at QP 28. The script isolates the failure stage by stage, and the manuscript's limitations section treats it as the principal open problem. It is documented here rather than omitted so that anyone rerunning the code knows what to expect.
