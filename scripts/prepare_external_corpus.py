"""Convert a downloaded FaceForensics++ or CelebDF-v2 tree into the manifest
schema used by the experiment suite.

The experiments in `experiments/` are written against a single manifest format
(the one `src/data/public_corpus.py` emits) so that the same code runs on the
public benchmark and on the access-controlled corpora. This script produces
that manifest for a dataset you have downloaded yourself; it does not download
anything and it does not copy video data, it only indexes what is already on
disk.

The critical field is `source_id`. Split routines group by it, so every
manipulated derivative must carry the identifier of the original it was made
from, otherwise an identity can appear on both sides of a train/test split.
Both layouts below encode that relationship in their filenames and this script
recovers it.

Layouts recognised
------------------
FaceForensics++ (as produced by the official download script):

    <root>/original_sequences/youtube/<c23|c40|raw>/videos/<id>.mp4
    <root>/manipulated_sequences/<Method>/<c23|c40|raw>/videos/<target>_<source>.mp4

  `<target>_<source>.mp4` is grouped under `<target>`, since the target video
  supplies the frames that were altered.

CelebDF-v2:

    <root>/Celeb-real/id<N>_<clip>.mp4
    <root>/YouTube-real/<nnnnn>.mp4
    <root>/Celeb-synthesis/id<N>_id<M>_<clip>.mp4

  Synthesised clips are grouped under `id<N>_<clip>`, the real clip they were
  derived from.

Usage
-----
    python scripts/prepare_external_corpus.py --root datasets/ffpp \\
        --layout ffpp --compression c23 --out datasets/ffpp/manifest.json

    python scripts/prepare_external_corpus.py --root datasets/celebdf \\
        --layout celebdf --out datasets/celebdf/manifest.json

Then point any experiment at it:

    python experiments/exp04_fcm_cross_dataset.py --corpus-root datasets/ffpp
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


FFPP_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures",
                "FaceShifter", "DeepFakeDetection")


def probe(path: str) -> Dict[str, int]:
    """Read width, height, fps and frame count without decoding the whole file."""
    if cv2 is None:
        return {"width": 0, "height": 0, "fps": 0, "n_frames": 0}
    cap = cv2.VideoCapture(path)
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        "fps": int(round(cap.get(cv2.CAP_PROP_FPS) or 0)),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
    }
    cap.release()
    return info


def _record(root: str, path: str, video_id: str, source_id: str,
            manipulation: str, quick: bool) -> Dict:
    info = {"width": 0, "height": 0, "fps": 30, "n_frames": 0} if quick else probe(path)
    return {
        "video_id": video_id,
        "source_id": source_id,
        "subject": source_id,
        "background": source_id,
        "width": info["width"],
        "height": info["height"],
        "n_frames": info["n_frames"],
        "fps": info["fps"] or 30,
        "crf": -1,                      # unknown: file was encoded by the dataset
        "codec": "external",
        "manipulation": manipulation,
        "seed": 0,
        "path": os.path.relpath(path, root),
        "mask_path": "",                # external corpora ship no pixel masks
        "sha256_16": "",
    }


def scan_ffpp(root: str, compression: str, quick: bool) -> List[Dict]:
    videos: List[Dict] = []

    orig_dir = os.path.join(root, "original_sequences", "youtube",
                            compression, "videos")
    if not os.path.isdir(orig_dir):
        # Some mirrors omit the "youtube" level
        alt = os.path.join(root, "original_sequences", compression, "videos")
        orig_dir = alt if os.path.isdir(alt) else orig_dir
    if not os.path.isdir(orig_dir):
        raise FileNotFoundError(
            f"no original sequences under {root} for compression '{compression}'")

    for fn in sorted(os.listdir(orig_dir)):
        if not fn.lower().endswith((".mp4", ".avi", ".mov")):
            continue
        sid = os.path.splitext(fn)[0]
        videos.append(_record(root, os.path.join(orig_dir, fn),
                              f"{sid}_authentic", sid, "none", quick))

    for method in FFPP_METHODS:
        mdir = os.path.join(root, "manipulated_sequences", method,
                            compression, "videos")
        if not os.path.isdir(mdir):
            continue
        for fn in sorted(os.listdir(mdir)):
            if not fn.lower().endswith((".mp4", ".avi", ".mov")):
                continue
            stem = os.path.splitext(fn)[0]
            m = re.match(r"^(\d+)_(\d+)$", stem)
            # Group under the target: its frames are the ones that were altered
            sid = m.group(1) if m else stem
            videos.append(_record(root, os.path.join(mdir, fn),
                                  f"{stem}_{method.lower()}", sid,
                                  method.lower(), quick))
    return videos


def scan_celebdf(root: str, quick: bool) -> List[Dict]:
    videos: List[Dict] = []

    for sub, manip in (("Celeb-real", "none"), ("YouTube-real", "none"),
                       ("Celeb-synthesis", "synthesis")):
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".mp4", ".avi", ".mov")):
                continue
            stem = os.path.splitext(fn)[0]
            if manip == "none":
                sid = stem
                vid = f"{stem}_authentic"
            else:
                # id<N>_id<M>_<clip> derives from id<N>_<clip>
                m = re.match(r"^(id\d+)_id\d+_(\d+)$", stem)
                sid = f"{m.group(1)}_{m.group(2)}" if m else stem
                vid = f"{stem}_synthesis"
            videos.append(_record(root, os.path.join(d, fn), vid, sid,
                                  manip, quick))
    if not videos:
        raise FileNotFoundError(f"no Celeb-DF subdirectories found under {root}")
    return videos


def build(root: str, layout: str, compression: str, out: Optional[str],
          quick: bool) -> Dict:
    if layout == "ffpp":
        videos = scan_ffpp(root, compression, quick)
    elif layout == "celebdf":
        videos = scan_celebdf(root, quick)
    else:
        raise ValueError(f"unknown layout {layout!r}")

    sources = sorted({v["source_id"] for v in videos})
    orphans = [v["video_id"] for v in videos
               if v["manipulation"] != "none"
               and v["source_id"] not in
               {x["source_id"] for x in videos if x["manipulation"] == "none"}]

    manifest = {
        "seed": 0,
        "layout": layout,
        "compression": compression if layout == "ffpp" else None,
        "n_sources": len(sources),
        "n_videos": len(videos),
        "external": True,
        "videos": videos,
    }

    out = out or os.path.join(root, "manifest.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"indexed {len(videos)} videos across {len(sources)} sources")
    print(f"manifest: {out}")
    by_manip: Dict[str, int] = {}
    for v in videos:
        by_manip[v["manipulation"]] = by_manip.get(v["manipulation"], 0) + 1
    for k in sorted(by_manip):
        print(f"  {k:20s} {by_manip[k]}")
    if orphans:
        print(f"\nwarning: {len(orphans)} manipulated videos have no matching "
              f"original; they will still be grouped by their own source_id, "
              f"e.g. {orphans[:3]}")
    if not quick and any(v["n_frames"] == 0 for v in videos):
        print("warning: some videos reported 0 frames; check the files decode")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset root directory")
    ap.add_argument("--layout", required=True, choices=["ffpp", "celebdf"])
    ap.add_argument("--compression", default="c23",
                    help="FF++ compression level (c23, c40, raw)")
    ap.add_argument("--out", default=None, help="manifest path (default: <root>/manifest.json)")
    ap.add_argument("--quick", action="store_true",
                    help="skip probing each file for resolution and length")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.root):
        print(f"not a directory: {args.root}", file=sys.stderr)
        return 1
    build(args.root, args.layout, args.compression, args.out, args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
