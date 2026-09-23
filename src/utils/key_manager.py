"""Key manager and metrics."""
import hashlib, hmac, struct
import numpy as np

class KeyManager:
    def __init__(self, key):
        if len(key) != 32:
            key = hashlib.sha256(key if isinstance(key, bytes) else key.encode()).digest()
        self.key = key

    def generate_watermark(self, length, seed=None):
        data = self.key + (struct.pack('>I', seed) if seed is not None else b'')
        bits = []
        counter = 0
        while len(bits) < length:
            h = hmac.new(self.key, data + struct.pack('>I', counter), hashlib.sha256).digest()
            for byte in h:
                for bp in range(8):
                    if len(bits) >= length:
                        break
                    bits.append(1 if ((byte >> bp) & 1) else -1)
            counter += 1
        return np.array(bits[:length], dtype=np.float64)

    @staticmethod
    def from_passphrase(p):
        return KeyManager(hashlib.sha256(p.encode()).digest())


def compute_psnr(original, watermarked):
    mse = np.mean((original.astype(float) - watermarked.astype(float))**2)
    return float('inf') if mse == 0 else 10 * np.log10(255.0**2 / mse)

def compute_ssim(img1, img2, C1=6.5025, C2=58.5225):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mu1, mu2 = img1.mean(), img2.mean()
    s1, s2 = np.var(img1), np.var(img2)
    s12 = np.mean((img1 - mu1) * (img2 - mu2))
    return float(((2*mu1*mu2 + C1)*(2*s12 + C2)) / ((mu1**2 + mu2**2 + C1)*(s1 + s2 + C2)))
