"""VeriMark Watermark Extractor and Tamper Detector."""
import numpy as np
import pywt
from scipy.linalg import svd


class WatermarkExtractor:
    def __init__(self, block_size=8, wavelet='db2', dwt_level=3, tamper_threshold=0.25):
        self.block_size = block_size
        self.wavelet = wavelet
        self.dwt_level = dwt_level
        self.tamper_threshold = tamper_threshold

    @staticmethod
    def rgb_to_y(frame):
        f = frame.astype(np.float64)
        return 0.299*f[:,:,0] + 0.587*f[:,:,1] + 0.114*f[:,:,2]

    def extract_from_subband(self, subband, ref_sigmas):
        b = self.block_size
        H, W = subband.shape
        nr, nc = H // b, W // b
        bits = np.zeros(nr * nc)
        idx = 0
        for i in range(nr):
            for j in range(nc):
                block = subband[i*b:(i+1)*b, j*b:(j+1)*b]
                _, s, _ = svd(block, full_matrices=False)
                bits[idx] = 1.0 if (s[0] - ref_sigmas[idx]) >= 0 else -1.0
                idx += 1
        return bits

    def compute_ber(self, extracted, original):
        n = min(len(extracted), len(original))
        return float(np.mean(extracted[:n] != original[:n]))

    def extract_frame(self, frame, metadata, original_watermark):
        Y = self.rgb_to_y(frame)
        coeffs = pywt.wavedec2(Y, self.wavelet, level=self.dwt_level)
        LH2, HL2, _ = coeffs[-2]

        bits_lh2 = self.extract_from_subband(LH2, metadata['ref_sigmas_lh2'])
        bits_hl2 = self.extract_from_subband(HL2, metadata['ref_sigmas_hl2'])

        ber_lh2 = self.compute_ber(bits_lh2, original_watermark)
        ber_hl2 = self.compute_ber(bits_hl2, original_watermark)
        ber_combined = (ber_lh2 + ber_hl2) / 2

        b = self.block_size
        nr_lh, nc_lh = LH2.shape[0]//b, LH2.shape[1]//b
        wm_ext = np.tile(original_watermark, (len(bits_lh2)//len(original_watermark))+1)[:len(bits_lh2)]
        tamper_scores = (bits_lh2 != wm_ext).astype(float)
        tamper_map = tamper_scores.reshape(nr_lh, nc_lh)

        tamper_rate = float(np.mean(tamper_map))
        is_tampered = tamper_rate > 0.15 or ber_combined > 0.15

        return {
            'ber_lh2': ber_lh2, 'ber_hl2': ber_hl2, 'ber_combined': ber_combined,
            'tamper_map': tamper_map, 'tamper_rate': tamper_rate,
            'is_tampered': is_tampered,
        }
