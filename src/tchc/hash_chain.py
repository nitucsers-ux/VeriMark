"""Temporal Consistency Hash Chain."""
import hashlib, struct, os
import numpy as np

class TemporalHashChain:
    def __init__(self, master_key, nonce_bits=128):
        self.master_key = master_key
        self.nonce_bits = nonce_bits
        self.h_prev = hashlib.sha256(master_key).digest()
        self.frame_index = 0
        self.chain_log = []

    def _nonce(self):
        return os.urandom(self.nonce_bits // 8)

    @staticmethod
    def perceptual_hash(luminance):
        import cv2
        img = cv2.resize(luminance.astype(np.uint8), (32, 32))
        mean = img.mean()
        bits = (img.flatten() > mean).astype(np.uint8)[:128]
        return np.packbits(bits).tobytes()

    def compute_link(self, luminance, frame_index=None, nonce=None):
        if frame_index is None:
            frame_index = self.frame_index
        if nonce is None:
            nonce = self._nonce()
        p_hash = self.perceptual_hash(luminance)
        data = self.h_prev + p_hash + struct.pack('>Q', frame_index) + nonce
        h_t = hashlib.sha256(data).digest()
        fragile_bits = h_t[:8]
        self.chain_log.append({'frame': frame_index, 'h_t': h_t.hex()})
        self.h_prev = h_t
        self.frame_index = frame_index + 1
        return h_t, fragile_bits, nonce

    def hash_bits_to_array(self, fragile_bits):
        return np.unpackbits(np.frombuffer(fragile_bits, dtype=np.uint8))[:64]


class ChainVerifier:
    def __init__(self, master_key):
        self.master_key = master_key

    def verify_chain(self, frames_y, extracted_bits, nonces):
        chain = TemporalHashChain(self.master_key)
        breaks = []
        for t, Y in enumerate(frames_y):
            _, frag, _ = chain.compute_link(Y, frame_index=t, nonce=nonces[t])
            if t < len(extracted_bits):
                expected = chain.hash_bits_to_array(frag)
                actual = extracted_bits[t]
                n = min(len(expected), len(actual))
                if not np.array_equal(expected[:n], actual[:n]):
                    breaks.append(t)
        total = max(len(frames_y) - 1, 1)
        return {
            'chain_intact': len(breaks) == 0,
            'breaks': breaks,
            'confidence': 1.0 - len(breaks)/total,
            'n_breaks': len(breaks),
        }
