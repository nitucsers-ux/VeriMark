"""VeriMark DWT-SVD Embedder — complete 5-stage pipeline."""
import numpy as np
import pywt
from scipy.linalg import svd


class DWTSVDEmbedder:
    def __init__(self, alpha=0.15, block_size=8, wavelet='db2', dwt_level=3):
        self.alpha = alpha
        self.block_size = block_size
        self.wavelet = wavelet
        self.dwt_level = dwt_level

    @staticmethod
    def rgb_to_ycbcr(frame):
        frame = frame.astype(np.float64)
        R, G, B = frame[:,:,0], frame[:,:,1], frame[:,:,2]
        Y  =  0.299*R + 0.587*G + 0.114*B
        Cb = -0.169*R - 0.331*G + 0.500*B + 128.0
        Cr =  0.500*R - 0.419*G - 0.081*B + 128.0
        return Y, Cb, Cr

    @staticmethod
    def ycbcr_to_rgb(Y, Cb, Cr):
        R = Y + 1.402*(Cr-128.0)
        G = Y - 0.344*(Cb-128.0) - 0.714*(Cr-128.0)
        B = Y + 1.772*(Cb-128.0)
        return np.clip(np.stack([R,G,B], axis=-1), 0, 255)

    def forward_dwt(self, Y):
        return pywt.wavedec2(Y, self.wavelet, level=self.dwt_level)

    def inverse_dwt(self, coeffs):
        return pywt.waverec2(coeffs, self.wavelet)

    def partition_blocks(self, subband):
        b = self.block_size
        H, W = subband.shape
        nr, nc = H // b, W // b
        blocks = [subband[i*b:(i+1)*b, j*b:(j+1)*b].copy()
                  for i in range(nr) for j in range(nc)]
        return blocks, nr, nc

    def reconstruct_blocks(self, blocks, subband, nr, nc):
        b = self.block_size
        result = subband.copy()
        idx = 0
        for i in range(nr):
            for j in range(nc):
                result[i*b:(i+1)*b, j*b:(j+1)*b] = blocks[idx]
                idx += 1
        return result

    def embed_in_subband(self, subband, watermark_bits):
        """Modulate each block's leading singular value (batched LAPACK path)."""
        from src.utils.fast_svd import modulate_leading, blockify
        _, nr, nc = blockify(subband, self.block_size)
        n = nr * nc
        if n == 0:
            return subband.copy(), np.zeros(0)
        wb = np.asarray(watermark_bits, dtype=float)
        if len(wb) < n:
            wb = np.tile(wb, (n // len(wb)) + 1)[:n]
        return modulate_leading(subband, wb[:n], self.alpha, self.block_size)

    def embed_frame(self, frame, watermark, tchc_bits=None):
        Y, Cb, Cr = self.rgb_to_ycbcr(frame.astype(np.float64))
        coeffs = self.forward_dwt(Y)
        LH2, HL2, HH2 = coeffs[-2]
        LH2_mod, ref_lh2 = self.embed_in_subband(LH2, watermark)
        HL2_mod, ref_hl2 = self.embed_in_subband(HL2, watermark)
        coeffs[-2] = (LH2_mod, HL2_mod, HH2)
        if tchc_bits is not None:
            HH1 = coeffs[-1][2].copy()
            flat = HH1.flatten()
            for i, bit in enumerate(tchc_bits[:min(64, len(flat))]):
                flat[i] = abs(flat[i]) if bit == 1 else -abs(flat[i])
            coeffs[-1] = (coeffs[-1][0], coeffs[-1][1], flat.reshape(HH1.shape))
        Y_rec = self.inverse_dwt(coeffs)
        Y_rec = Y_rec[:Y.shape[0], :Y.shape[1]]
        wm_frame = self.ycbcr_to_rgb(Y_rec, Cb, Cr)
        return np.clip(wm_frame, 0, 255).astype(np.uint8), {
            'ref_sigmas_lh2': ref_lh2,
            'ref_sigmas_hl2': ref_hl2,
        }

    def compute_theoretical_psnr(self, frame_shape):
        M, N = frame_shape
        sub_H = M // 4
        sub_W = N // 4
        K = 2 * ((sub_H // self.block_size) * (sub_W // self.block_size))
        return 10 * np.log10((255**2 * M * N) / (K * self.alpha**2))
