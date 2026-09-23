"""Run the complete reviewer-response experiment suite.

Each experiment is independent and writes its own JSON/CSV into results/.
Failures are reported but do not stop the remaining experiments, so a long run
on a slow machine still produces everything it can.

Usage
    python experiments/run_all.py                 # default (fast) sizes
    python experiments/run_all.py --full          # sizes used in the manuscript
    python experiments/run_all.py --only exp03 exp08
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FAST = {
    "exp00": ["--sources", "2", "--frames", "2"],
    "exp01": ["--sources", "4", "--frames", "3"],
    "exp02": ["--sources", "3", "--frames", "6"],
    "exp03": ["--sources", "10", "--frames", "24"],
    "exp04": ["--frames", "2", "--epochs", "10"],
    "exp05": ["--holdout", "texture", "--frames", "1", "--epochs", "8"],
    "exp06": ["--frames", "2"],
    "exp07": ["--sources", "4", "--frames", "2"],
    "exp08": [],
    "exp10": ["--sources", "6", "--frames", "2"],
    "exp11": ["--frames", "2", "--epochs", "10"],
}

FULL = {
    "exp00": ["--sources", "6", "--frames", "4"],
    "exp01": ["--sources", "10", "--frames", "6"],
    "exp02": ["--sources", "10", "--frames", "16"],
    "exp03": ["--sources", "10", "--frames", "32"],
    "exp04": ["--frames", "6", "--epochs", "20"],
    "exp05": ["--holdout", "texture", "--frames", "4", "--epochs", "20"],
    "exp06": ["--frames", "6"],
    "exp07": ["--sources", "10", "--frames", "6"],
    "exp08": [],
    "exp10": ["--sources", "10", "--frames", "6"],
    "exp11": ["--frames", "6", "--epochs", "25"],
}

SCRIPTS = {
    "exp00": "exp00_robustness_diagnosis.py",
    "exp01": "exp01_perturbation_distributions.py",
    "exp02": "exp02_tchc_transcode_stability.py",
    "exp03": "exp03_composite_temporal_attacks.py",
    "exp04": "exp04_fcm_cross_dataset.py",
    "exp05": "exp05_unseen_manipulation.py",
    "exp06": "exp06_bootstrap_ci.py",
    "exp07": "exp07_adaptive_removal.py",
    "exp08": "exp08_metadata_overhead.py",
    "exp10": "exp10_ablation_fixed_hparams.py",
    "exp11": "exp11_hybrid_fusion.py",
}

ORDER = ["exp08", "exp03", "exp01", "exp02", "exp00", "exp04",
         "exp05", "exp11", "exp06", "exp07", "exp10"]


def ensure_corpus() -> bool:
    manifest = os.path.join(ROOT, "datasets", "vm_publicbench", "manifest.json")
    if os.path.exists(manifest):
        return True
    print("Public corpus not found; building it first "
          "(a few minutes, one time only)...")
    r = subprocess.run([sys.executable, "-m", "src.data.public_corpus",
                        "--root", "datasets/vm_publicbench",
                        "--sources", "10", "--frames", "32"], cwd=ROOT)
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="use the sizes reported in the manuscript")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    if not ensure_corpus():
        print("could not build the corpus; aborting")
        return 1

    sizes = FULL if args.full else FAST
    todo = args.only if args.only else ORDER
    results = []

    for name in todo:
        if name not in SCRIPTS:
            print(f"unknown experiment {name}")
            continue
        cmd = [sys.executable, os.path.join("experiments", SCRIPTS[name])] + sizes.get(name, [])
        print(f"\n{'='*74}\n{name}: {' '.join(cmd[1:])}\n{'='*74}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        dt = time.time() - t0
        results.append((name, r.returncode == 0, dt))
        print(f"[{name}] {'ok' if r.returncode == 0 else 'FAILED'} in {dt:.1f}s")

    print(f"\n{'='*74}\nSummary\n{'='*74}")
    for name, ok, dt in results:
        print(f"  {name:>6} {'ok' if ok else 'FAILED':>7} {dt:>8.1f}s")
    failed = [n for n, ok, _ in results if not ok]
    if failed:
        print(f"\nfailed: {', '.join(failed)}")
        return 1
    print("\nAll experiments completed. Outputs in results/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
