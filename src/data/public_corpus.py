"""Reproducible public-data benchmark corpus for VeriMark (VM-PublicBench).

Motivation
----------
FaceForensics++ and CelebDF-v2 require signed access agreements, so experiments
built on them cannot be re-executed by an arbitrary reader. To make every
algorithmic claim in the paper independently verifiable, this module constructs
a deterministic video corpus from public-domain imagery that ships with
scikit-image, and applies *real* manipulation operators (Poisson seamless
cloning, Telea inpainting, temporal splicing, texture re-rendering) rather than
synthetic noise.

The corpus is not a substitute for FF++/CelebDF-v2 as a measure of deepfake
realism. It is a substitute for them as a measure of *watermark behaviour*:
BER under codec transcoding, hash-chain stability, singular-value perturbation
statistics, and tamper-decision behaviour depend on the geometry and statistics
of the manipulation, all of which are reproduced faithfully here.

Every function is seeded; calling `build_corpus` twice with the same seed
produces byte-identical video files.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError("public_corpus requires opencv-python-headless") from exc


# --------------------------------------------------------------------------
# Public-domain source imagery (ships with scikit-image; no download needed)
# --------------------------------------------------------------------------

def _source_images() -> Dict[str, np.ndarray]:
    """Load public-domain RGB images bundled with scikit-image."""
    from skimage import data

    imgs = {
        "astronaut": data.astronaut(),        # NASA, public domain
        "chelsea": data.chelsea(),            # CC0
        "coffee": data.coffee(),              # CC0
        "rocket": data.rocket(),              # public domain
    }
    out = {}
    for k, v in imgs.items():
        if v.ndim == 2:
            v = np.stack([v] * 3, axis=-1)
        out[k] = np.ascontiguousarray(v[:, :, :3].astype(np.uint8))
    return out


# --------------------------------------------------------------------------
# Corpus specification
# --------------------------------------------------------------------------

MANIPULATIONS = ("swap", "texture", "inpaint", "splice")


@dataclass
class VideoSpec:
    """Identity of one corpus video. `source_id` groups all derivatives."""
    video_id: str
    source_id: str          # groups authentic + all manipulated derivatives
    subject: str            # which public-domain image provides the subject
    background: str
    width: int
    height: int
    n_frames: int
    fps: int
    crf: int
    codec: str
    manipulation: str       # "none" for authentic
    seed: int


# --------------------------------------------------------------------------
# Frame synthesis
# --------------------------------------------------------------------------

def _pan_crop(img: np.ndarray, t: float, out_hw: Tuple[int, int],
              amplitude: float = 0.35) -> np.ndarray:
    """Crop a window that pans smoothly across `img` as a function of t in [0,1]."""
    H, W = img.shape[:2]
    oh, ow = out_hw
    scale = max(oh / H, ow / W) * 1.06
    big = cv2.resize(img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_CUBIC)
    BH, BW = big.shape[:2]
    max_dx, max_dy = BW - ow, BH - oh
    cx = 0.5 + amplitude * np.sin(2 * np.pi * t)
    cy = 0.5 + amplitude * np.cos(2 * np.pi * t * 0.7)
    x0 = int(np.clip(cx * max_dx, 0, max_dx))
    y0 = int(np.clip(cy * max_dy, 0, max_dy))
    return big[y0:y0 + oh, x0:x0 + ow].copy()


def _subject_patch(img: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Extract a face-scale patch from the upper-centre of a subject image."""
    H, W = img.shape[:2]
    s = min(H, W) // 2
    y0 = max(0, H // 6)
    x0 = max(0, (W - s) // 2)
    patch = img[y0:y0 + s, x0:x0 + s]
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_CUBIC)


def subject_region(width: int, height: int, t: float) -> Tuple[int, int, int]:
    """Centre and radius of the subject ('face') region for frame at time t.

    Returns (cx, cy, size). The region moves slowly, mimicking a talking head.
    """
    size = int(min(width, height) * 0.44)
    cx = int(width * (0.5 + 0.06 * np.sin(2 * np.pi * t * 1.3)))
    cy = int(height * (0.44 + 0.04 * np.cos(2 * np.pi * t * 0.9)))
    return cx, cy, size


def render_authentic_frames(spec: VideoSpec,
                            sources: Dict[str, np.ndarray]) -> List[np.ndarray]:
    """Render the authentic frame sequence for a video spec."""
    rng = np.random.default_rng(spec.seed)
    bg_img = sources[spec.background]
    subj_img = sources[spec.subject]
    size_ref = subject_region(spec.width, spec.height, 0.0)[2]
    patch = _subject_patch(subj_img, size_ref, rng)

    frames = []
    for i in range(spec.n_frames):
        t = i / max(spec.n_frames - 1, 1)
        frame = _pan_crop(bg_img, t, (spec.height, spec.width))
        cx, cy, size = subject_region(spec.width, spec.height, t)
        p = cv2.resize(patch, (size, size), interpolation=cv2.INTER_CUBIC)
        # Elliptical alpha mask so the subject blends like a real head crop
        mask = np.zeros((size, size), np.float32)
        cv2.ellipse(mask, (size // 2, size // 2),
                    (int(size * 0.42), int(size * 0.48)), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), size * 0.045)[..., None]
        y0, x0 = cy - size // 2, cx - size // 2
        y0 = int(np.clip(y0, 0, spec.height - size))
        x0 = int(np.clip(x0, 0, spec.width - size))
        roi = frame[y0:y0 + size, x0:x0 + size].astype(np.float32)
        frame[y0:y0 + size, x0:x0 + size] = (
            mask * p.astype(np.float32) + (1 - mask) * roi).astype(np.uint8)
        frames.append(frame)
    return frames


# --------------------------------------------------------------------------
# Manipulation operators (real image operations, not noise)
# --------------------------------------------------------------------------

def apply_swap(frames: List[np.ndarray], spec: VideoSpec,
               sources: Dict[str, np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Identity swap via Poisson seamless cloning -- the blending stage used by
    real face-swap pipelines (FaceSwap, SimSwap, DeepFaceLab all finish this way).
    """
    rng = np.random.default_rng(spec.seed + 101)
    donors = [k for k in sources if k != spec.subject]
    donor = sources[donors[int(rng.integers(len(donors)))]]
    out, masks = [], []
    for i, f in enumerate(frames):
        t = i / max(len(frames) - 1, 1)
        cx, cy, size = subject_region(spec.width, spec.height, t)
        cx = int(np.clip(cx, size // 2 + 1, spec.width - size // 2 - 1))
        cy = int(np.clip(cy, size // 2 + 1, spec.height - size // 2 - 1))
        src = _subject_patch(donor, size, rng)
        m = np.zeros((size, size), np.uint8)
        cv2.ellipse(m, (size // 2, size // 2),
                    (int(size * 0.40), int(size * 0.46)), 0, 0, 360, 255, -1)
        blended = cv2.seamlessClone(src, f, m, (cx, cy), cv2.NORMAL_CLONE)
        out.append(blended)
        full = np.zeros(f.shape[:2], np.uint8)
        y0, x0 = cy - size // 2, cx - size // 2
        full[y0:y0 + size, x0:x0 + size] = m
        masks.append(full)
    return out, masks


def apply_texture(frames: List[np.ndarray], spec: VideoSpec,
                  sources: Dict[str, np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Texture re-rendering that preserves geometry -- the NeuralTextures analogue.

    The subject region is decomposed with a bilateral filter into structure and
    detail; the detail layer is replaced by re-synthesised texture while the
    structure (and therefore all geometry) is left untouched.
    """
    out, masks = [], []
    for i, f in enumerate(frames):
        t = i / max(len(frames) - 1, 1)
        cx, cy, size = subject_region(spec.width, spec.height, t)
        y0 = int(np.clip(cy - size // 2, 0, spec.height - size))
        x0 = int(np.clip(cx - size // 2, 0, spec.width - size))
        g = f.copy()
        roi = g[y0:y0 + size, x0:x0 + size]
        structure = cv2.bilateralFilter(roi, 9, 75, 75)
        detail = roi.astype(np.int16) - structure.astype(np.int16)
        # Re-synthesise detail: rotate the detail field and rescale its energy
        new_detail = np.rot90(detail, 2).astype(np.float32) * 0.85
        new_roi = np.clip(structure.astype(np.float32) + new_detail, 0, 255).astype(np.uint8)
        m = np.zeros((size, size), np.float32)
        cv2.ellipse(m, (size // 2, size // 2),
                    (int(size * 0.38), int(size * 0.44)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), size * 0.05)[..., None]
        g[y0:y0 + size, x0:x0 + size] = (
            m * new_roi + (1 - m) * roi).astype(np.uint8)
        out.append(g)
        full = np.zeros(f.shape[:2], np.uint8)
        full[y0:y0 + size, x0:x0 + size] = (m[..., 0] > 0.3).astype(np.uint8) * 255
        masks.append(full)
    return out, masks


def apply_inpaint(frames: List[np.ndarray], spec: VideoSpec,
                  sources: Dict[str, np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Object removal by Telea inpainting (the ProPainter analogue)."""
    out, masks = [], []
    rng = np.random.default_rng(spec.seed + 202)
    bx = int(spec.width * (0.16 + 0.04 * rng.random()))
    by = int(spec.height * (0.60 + 0.04 * rng.random()))
    bw, bh = int(spec.width * 0.20), int(spec.height * 0.22)
    for f in frames:
        m = np.zeros(f.shape[:2], np.uint8)
        cv2.rectangle(m, (bx, by), (bx + bw, min(by + bh, spec.height - 1)), 255, -1)
        out.append(cv2.inpaint(f, m, 3, cv2.INPAINT_TELEA))
        masks.append(m)
    return out, masks


def apply_splice(frames: List[np.ndarray], spec: VideoSpec,
                 sources: Dict[str, np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Temporal splice: a contiguous run of frames is replaced by frames drawn
    from a different point in the same sequence. Every spliced frame is
    pixel-wise authentic; only the ordering is falsified.
    """
    n = len(frames)
    a = n // 3
    b = min(a + max(3, n // 8), n)
    donor = list(range(n))[::-1]
    out = [f.copy() for f in frames]
    masks = [np.zeros(frames[0].shape[:2], np.uint8) for _ in range(n)]
    for k in range(a, b):
        out[k] = frames[donor[k]].copy()
        masks[k][:] = 255      # whole frame is out of place
    return out, masks


MANIP_FUNCS = {
    "swap": apply_swap,
    "texture": apply_texture,
    "inpaint": apply_inpaint,
    "splice": apply_splice,
}


# --------------------------------------------------------------------------
# Encoding (real H.264 / H.265 via ffmpeg)
# --------------------------------------------------------------------------

def encode_video(frames: List[np.ndarray], path: str, fps: int = 30,
                 codec: str = "libx264", crf: int = 23,
                 preset: str = "medium") -> str:
    """Encode frames to disk with a real video codec. Returns the path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", codec, "-crf", str(crf), "-preset", preset,
        "-pix_fmt", "yuv420p",
    ]
    if codec == "libx265":
        cmd += ["-x265-params", "log-level=none"]
    cmd += [path]
    p = subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames),
                       capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.decode()[:400]}")
    return path


def decode_video(path: str, max_frames: int | None = None) -> List[np.ndarray]:
    """Decode a video file to a list of RGB frames."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return frames


def transcode(in_path: str, out_path: str, codec: str = "libx264",
              qp: int = 28, scale: float | None = None,
              preset: str = "medium") -> str:
    """Re-encode an existing file at a given QP (and optionally rescale).

    Uses fixed-QP mode so the reported QP is the true quantisation parameter,
    not a rate-factor approximation.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    vf = []
    if scale and scale != 1.0:
        vf = ["-vf", f"scale=iw*{scale}:ih*{scale}:flags=bicubic"]
    if codec == "libx264":
        qopt = ["-x264-params", f"qp={qp}"]
    else:
        qopt = ["-x265-params", f"qp={qp}:log-level=none"]
    cmd = (["ffmpeg", "-y", "-loglevel", "error", "-i", in_path]
           + vf + ["-c:v", codec, "-preset", preset] + qopt
           + ["-pix_fmt", "yuv420p", out_path])
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg transcode failed: {p.stderr.decode()[:400]}")
    return out_path


# --------------------------------------------------------------------------
# Corpus construction
# --------------------------------------------------------------------------

def make_specs(n_sources: int = 12, n_frames: int = 48, fps: int = 30,
               seed: int = 20260915) -> List[VideoSpec]:
    """Build the corpus manifest: authentic videos plus manipulated derivatives.

    `source_id` is shared by an authentic video and all of its manipulated
    derivatives, so that video-level splits can never leak a source across
    train/validation/test.
    """
    rng = np.random.default_rng(seed)
    names = list(_source_images().keys())
    resolutions = [(854, 480), (1280, 720), (640, 360)]
    specs: List[VideoSpec] = []
    for i in range(n_sources):
        subject = names[i % len(names)]
        background = names[(i + 1 + i // len(names)) % len(names)]
        w, h = resolutions[i % len(resolutions)]
        crf = [20, 23, 26][i % 3]
        codec = "libx264" if i % 3 != 2 else "libx265"
        sid = f"src{i:03d}"
        base = dict(source_id=sid, subject=subject, background=background,
                    width=w, height=h, n_frames=n_frames, fps=fps, crf=crf,
                    codec=codec, seed=int(rng.integers(1 << 30)))
        specs.append(VideoSpec(video_id=f"{sid}_authentic",
                               manipulation="none", **base))
        for m in MANIPULATIONS:
            specs.append(VideoSpec(video_id=f"{sid}_{m}", manipulation=m, **base))
    return specs


def build_corpus(root: str, n_sources: int = 12, n_frames: int = 48,
                 seed: int = 20260915, verbose: bool = True,
                 resume: bool = True) -> Dict:
    """Materialise the corpus on disk and return its manifest."""
    sources = _source_images()
    specs = make_specs(n_sources=n_sources, n_frames=n_frames, seed=seed)
    os.makedirs(root, exist_ok=True)
    manifest = {"seed": seed, "n_sources": n_sources, "n_frames": n_frames,
                "videos": []}

    authentic_cache: Dict[str, List[np.ndarray]] = {}
    for spec in specs:
        vpath_chk = os.path.join(root, "videos", f"{spec.video_id}.mp4")
        if resume and os.path.exists(vpath_chk) and spec.manipulation != "none":
            with open(vpath_chk, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()[:16]
            rec = asdict(spec)
            rec.update(path=os.path.relpath(vpath_chk, root),
                       mask_path=os.path.join("masks", f"{spec.video_id}.npz"),
                       sha256_16=digest)
            manifest["videos"].append(rec)
            if verbose:
                print(f"  skip  {spec.video_id:24s} (exists)")
            continue
        if spec.manipulation == "none":
            frames = render_authentic_frames(spec, sources)
            authentic_cache[spec.source_id] = frames
            masks = [np.zeros(frames[0].shape[:2], np.uint8)] * len(frames)
            if resume and os.path.exists(vpath_chk):
                with open(vpath_chk, "rb") as fh:
                    digest = hashlib.sha256(fh.read()).hexdigest()[:16]
                rec = asdict(spec)
                rec.update(path=os.path.relpath(vpath_chk, root),
                           mask_path=os.path.join("masks", f"{spec.video_id}.npz"),
                           sha256_16=digest)
                manifest["videos"].append(rec)
                if verbose:
                    print(f"  skip  {spec.video_id:24s} (exists)")
                continue
        else:
            base = authentic_cache[spec.source_id]
            frames, masks = MANIP_FUNCS[spec.manipulation](base, spec, sources)

        vpath = os.path.join(root, "videos", f"{spec.video_id}.mp4")
        encode_video(frames, vpath, fps=spec.fps, codec=spec.codec, crf=spec.crf)
        mpath = os.path.join(root, "masks", f"{spec.video_id}.npz")
        os.makedirs(os.path.dirname(mpath), exist_ok=True)
        np.savez_compressed(mpath, masks=np.array(masks, dtype=np.uint8))

        with open(vpath, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()[:16]
        rec = asdict(spec)
        rec.update(path=os.path.relpath(vpath, root),
                   mask_path=os.path.relpath(mpath, root), sha256_16=digest)
        manifest["videos"].append(rec)
        if verbose:
            print(f"  built {spec.video_id:24s} {spec.width}x{spec.height} "
                  f"{spec.codec} crf{spec.crf} sha={digest}")

    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def load_manifest(root: str) -> Dict:
    with open(os.path.join(root, "manifest.json")) as fh:
        return json.load(fh)


def video_level_splits(manifest: Dict, seed: int = 7,
                       ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2)
                       ) -> Dict[str, List[str]]:
    """Partition by `source_id` so that no source video and none of its
    manipulated derivatives can appear in more than one split.
    """
    sids = sorted({v["source_id"] for v in manifest["videos"]})
    rng = np.random.default_rng(seed)
    rng.shuffle(sids)
    n = len(sids)
    n_tr = max(1, int(round(ratios[0] * n)))
    n_va = max(1, int(round(ratios[1] * n)))
    n_tr = min(n_tr, n - 2)
    n_va = min(n_va, n - n_tr - 1)
    return {"train": sids[:n_tr],
            "val": sids[n_tr:n_tr + n_va],
            "test": sids[n_tr + n_va:]}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build the VM-PublicBench corpus")
    ap.add_argument("--root", default="datasets/vm_publicbench")
    ap.add_argument("--sources", type=int, default=12)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    man = build_corpus(args.root, args.sources, args.frames, args.seed,
                       resume=not args.no_resume)
    print(f"\nBuilt {len(man['videos'])} videos in {args.root}")
    print("Splits:", json.dumps(video_level_splits(man), indent=2))
