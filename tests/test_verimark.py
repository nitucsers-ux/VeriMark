"""Unit tests for the VeriMark core (embedding, extraction, TCHC, keys)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

from src.embedding.dwt_svd_embedder import DWTSVDEmbedder
from src.extraction.watermark_extractor import WatermarkExtractor
from src.utils.key_manager import KeyManager, compute_psnr, compute_ssim

H, W = 480, 848  # divisible by 16 for clean 3-level DWT


@pytest.fixture(scope='module')
def setup():
    rng = np.random.default_rng(1)
    frame = rng.integers(30, 225, (H, W, 3)).astype(np.uint8)
    embedder = DWTSVDEmbedder(alpha=0.15, block_size=8, wavelet='db2', dwt_level=3)
    extractor = WatermarkExtractor(block_size=8, wavelet='db2', dwt_level=3)
    km = KeyManager.from_passphrase('test-key')
    wm = km.generate_watermark((H // 4 // 8) * (W // 4 // 8))
    return frame, embedder, extractor, wm


def test_watermark_is_bipolar_and_deterministic():
    km = KeyManager.from_passphrase('abc')
    w1, w2 = km.generate_watermark(256), km.generate_watermark(256)
    assert set(np.unique(w1)) <= {-1.0, 1.0}
    assert np.array_equal(w1, w2)
    assert not np.array_equal(w1, KeyManager.from_passphrase('xyz').generate_watermark(256))


def test_embedding_imperceptible(setup):
    frame, embedder, _, wm = setup
    wf, _ = embedder.embed_frame(frame, wm)
    assert wf.shape == frame.shape and wf.dtype == np.uint8
    assert compute_psnr(frame, wf) > 40.0
    assert compute_ssim(frame[:, :, 0].astype(float), wf[:, :, 0].astype(float)) > 0.98


def test_clean_extraction_low_ber(setup):
    frame, embedder, extractor, wm = setup
    wf, meta = embedder.embed_frame(frame, wm)
    r = extractor.extract_frame(wf, meta, wm)
    assert r['ber_combined'] < 0.05
    assert not r['is_tampered']


def test_region_tamper_detected(setup):
    frame, embedder, extractor, wm = setup
    wf, meta = embedder.embed_frame(frame, wm)
    t = wf.copy()
    rng = np.random.default_rng(9)
    region = rng.integers(0, 255, (6 * H // 8 - H // 8, 6 * W // 8 - W // 8, 3), dtype=np.uint8)
    t[H//8:6*H//8, W//8:6*W//8] = region  # large semantic edit (>1/3 of frame)
    r = extractor.extract_frame(t, meta, wm)
    assert r['is_tampered']
    assert r['tamper_rate'] > 0.15


def test_tchc_detects_temporal_attacks():
    cv2 = pytest.importorskip('cv2')
    from src.tchc.hash_chain import TemporalHashChain, ChainVerifier
    key = b'0123456789abcdef0123456789abcdef'
    rng = np.random.default_rng(3)
    lum = [rng.integers(0, 255, (120, 160)).astype(float) for _ in range(10)]
    chain = TemporalHashChain(key)
    nonces, bits = [], []
    for i, Y in enumerate(lum):
        _, frag, nonce = chain.compute_link(Y, frame_index=i)
        nonces.append(nonce)
        bits.append(chain.hash_bits_to_array(frag))
    v = ChainVerifier(key)
    assert v.verify_chain(lum, bits, nonces)['chain_intact']
    # deletion
    r = v.verify_chain(lum[:4] + lum[6:], bits[:4] + bits[6:], nonces[:4] + nonces[6:])
    assert not r['chain_intact']
    # reordering
    l2, b2 = lum[:], bits[:]
    l2[3], l2[7] = l2[7], l2[3]
    b2[3], b2[7] = b2[7], b2[3]
    assert not v.verify_chain(l2, b2, nonces)['chain_intact']
