"""BER benchmark under benign distortions (mirrors paper Table 3 protocol)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.embedding.dwt_svd_embedder import DWTSVDEmbedder
from src.extraction.watermark_extractor import WatermarkExtractor
from src.utils.key_manager import KeyManager

try:
    import cv2
except ImportError:
    sys.exit('This benchmark needs OpenCV: pip install opencv-python-headless')


def distortions():
    return {
        'no_distortion': lambda f: f,
        'gaussian_blur_1.5': lambda f: cv2.GaussianBlur(f, (0, 0), 1.5),
        'awgn_35dB': lambda f: np.clip(
            f.astype(float) + np.random.normal(0, 255 / 10**(35/20), f.shape), 0, 255
        ).astype(np.uint8),
        'jpeg_qf70': lambda f: cv2.imdecode(
            cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR),
        'scaling_0.75': lambda f: cv2.resize(
            cv2.resize(f, None, fx=0.75, fy=0.75), (f.shape[1], f.shape[0])),
    }


def main(n_frames=25, h=480, w=854, seed=0):
    rng = np.random.default_rng(seed)
    embedder = DWTSVDEmbedder(alpha=0.15)
    extractor = WatermarkExtractor()
    km = KeyManager.from_passphrase('verimark-benchmark')
    watermark = km.generate_watermark((h // 4 // 8) * (w // 4 // 8))

    frames = [rng.integers(0, 255, (h, w, 3)).astype(np.uint8) for _ in range(n_frames)]
    print(f'{"distortion":24s} BER')
    for name, fn in distortions().items():
        bers = []
        for f in frames:
            wf, meta = embedder.embed_frame(f, watermark)
            r = extractor.extract_frame(fn(wf), meta, watermark)
            bers.append(r['ber_combined'])
        print(f'{name:24s} {np.mean(bers):.4f}')


if __name__ == '__main__':
    main()
