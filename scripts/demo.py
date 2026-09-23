"""End-to-end VeriMark demo: embed -> verify -> tamper -> detect.

Runs on synthetic frames so it needs no dataset. Swap `make_frames`
for cv2.VideoCapture frames to run on real video.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.embedding.dwt_svd_embedder import DWTSVDEmbedder
from src.extraction.watermark_extractor import WatermarkExtractor
from src.tchc.hash_chain import TemporalHashChain, ChainVerifier
from src.utils.key_manager import KeyManager, compute_psnr, compute_ssim


def make_frames(n=12, h=480, w=854, seed=7):
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 215, (h, w, 3)).astype(np.uint8)
    frames = []
    for t in range(n):
        f = np.roll(base, 3 * t, axis=1).copy()
        frames.append(f)
    return frames


def main():
    embedder = DWTSVDEmbedder(alpha=0.15, block_size=8, wavelet='db2', dwt_level=3)
    extractor = WatermarkExtractor(block_size=8, wavelet='db2', dwt_level=3)
    km = KeyManager.from_passphrase('verimark-demo')

    frames = make_frames()
    h, w = frames[0].shape[:2]
    n_blocks = (h // 4 // 8) * (w // 4 // 8)
    watermark = km.generate_watermark(n_blocks)

    print('=== 1. Embedding ===')
    wm_frames, metas = [], []
    for f in frames:
        wf, meta = embedder.embed_frame(f, watermark)
        wm_frames.append(wf); metas.append(meta)
    psnr = np.mean([compute_psnr(a, b) for a, b in zip(frames, wm_frames)])
    print(f'mean PSNR: {psnr:.2f} dB')

    print('=== 2. Authentic verification ===')
    r = extractor.extract_frame(wm_frames[0], metas[0], watermark)
    print(f'BER: {r["ber_combined"]:.4f} | tampered: {r["is_tampered"]}')

    print('=== 3. Spatial tampering (simulated face swap) ===')
    t = wm_frames[0].copy()
    t[h//8:6*h//8, w//8:6*w//8] = np.random.randint(0, 255, (6*h//8 - h//8, 6*w//8 - w//8, 3))
    r = extractor.extract_frame(t, metas[0], watermark)
    print(f'BER: {r["ber_combined"]:.4f} | tampered: {r["is_tampered"]} | tamper rate: {r["tamper_rate"]:.3f}')

    print('=== 4. TCHC temporal attacks ===')
    key = b'verimark-demo-key-256bit-000000!'[:32]
    chain = TemporalHashChain(key)
    lum, nonces, bits = [], [], []
    for i, f in enumerate(wm_frames):
        Y = 0.299*f[:,:,0] + 0.587*f[:,:,1] + 0.114*f[:,:,2]
        lum.append(Y)
        _, frag, nonce = chain.compute_link(Y, frame_index=i)
        nonces.append(nonce); bits.append(chain.hash_bits_to_array(frag))
    v = ChainVerifier(key)
    print('authentic chain intact:', v.verify_chain(lum, bits, nonces)['chain_intact'])
    dele = v.verify_chain(lum[:5] + lum[7:], bits[:5] + bits[7:], nonces[:5] + nonces[7:])
    print('frame-deletion detected:', not dele['chain_intact'], f'({dele["n_breaks"]} breaks)')


if __name__ == '__main__':
    main()
