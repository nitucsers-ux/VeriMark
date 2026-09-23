"""Dependency-free NumPy implementation of the Fragility Control Module.

Why this exists
---------------
`src/fcm/model.py` defines the FCM in PyTorch for GPU training, matching the
architecture described in the paper. That implementation requires a CUDA-linked
wheel on many platforms, which makes an independent reviewer's reproduction
attempt depend on the availability of a specific accelerator stack.

This module reimplements the same network -- convolution, batch-free ReLU
stack, global average pooling, sigmoid readout -- using only NumPy, with
explicit forward and backward passes and an Adam optimiser. It trains on CPU
in seconds for the compact configuration and produces the numbers reported for
the public reproduction benchmark. Gradients are verified against finite
differences in `tests/test_fcm_numpy.py`.

Two configurations are provided:

  reference : channels (32, 64, 128, 128)  -- the architecture in the paper
  compact   : channels (16, 32)            -- used for the public reproduction

`parameter_count()` reports the exact trainable parameter count for either,
so the figure quoted in the manuscript is computed rather than asserted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

CONFIGS: Dict[str, Tuple[int, ...]] = {
    "reference": (32, 64, 128, 128),
    "compact": (16, 32),
}


# --------------------------------------------------------------------------
# im2col helpers
# --------------------------------------------------------------------------

def im2col(x: np.ndarray, k: int, pad: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """(N, C, H, W) -> (N, C*k*k, H_out*W_out) with zero padding."""
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho, wo = h + 2 * pad - k + 1, w + 2 * pad - k + 1
    # stride tricks: (N, C, k, k, ho, wo)
    s = xp.strides
    view = np.lib.stride_tricks.as_strided(
        xp, shape=(n, c, k, k, ho, wo),
        strides=(s[0], s[1], s[2], s[3], s[2], s[3]), writeable=False)
    cols = view.reshape(n, c * k * k, ho * wo)
    return np.ascontiguousarray(cols), (ho, wo)


def col2im(cols: np.ndarray, x_shape: Tuple[int, ...], k: int, pad: int,
           out_hw: Tuple[int, int]) -> np.ndarray:
    """Adjoint of im2col: scatter-add columns back into an image tensor."""
    n, c, h, w = x_shape
    ho, wo = out_hw
    xp = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=cols.dtype)
    cols = cols.reshape(n, c, k, k, ho, wo)
    for i in range(k):
        for j in range(k):
            xp[:, :, i:i + ho, j:j + wo] += cols[:, :, i, j]
    return xp[:, :, pad:pad + h, pad:pad + w] if pad else xp


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------

class Conv2d:
    def __init__(self, cin: int, cout: int, k: int = 3, pad: int = 1,
                 rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(0)
        fan_in = cin * k * k
        # He initialisation, appropriate for the ReLU stack that follows
        self.W = rng.normal(0, np.sqrt(2.0 / fan_in), (cout, cin, k, k))
        self.b = np.zeros(cout)
        self.k, self.pad, self.cin, self.cout = k, pad, cin, cout
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        cols, (ho, wo) = im2col(x, self.k, self.pad)
        Wr = self.W.reshape(self.cout, -1)
        out = np.einsum("oi,nij->noj", Wr, cols) + self.b[None, :, None]
        self._cache = (x.shape, cols, (ho, wo))
        return out.reshape(x.shape[0], self.cout, ho, wo)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        x_shape, cols, (ho, wo) = self._cache
        n = x_shape[0]
        g = grad.reshape(n, self.cout, ho * wo)
        self.dW = np.einsum("noj,nij->oi", g, cols).reshape(self.W.shape)
        self.db = g.sum(axis=(0, 2))
        Wr = self.W.reshape(self.cout, -1)
        dcols = np.einsum("oi,noj->nij", Wr, g)
        return col2im(dcols, x_shape, self.k, self.pad, (ho, wo))

    def params(self):
        return [("W", self.W, self.dW), ("b", self.b, self.db)]


class ReLU:
    def forward(self, x):
        self._m = x > 0
        return x * self._m

    def backward(self, g):
        return g * self._m

    def params(self):
        return []


class GlobalAvgPool:
    def forward(self, x):
        self._shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, g):
        n, c, h, w = self._shape
        return np.repeat(np.repeat((g / (h * w))[:, :, None, None], h, 2), w, 3)

    def params(self):
        return []


class Linear:
    def __init__(self, nin: int, nout: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(1)
        self.W = rng.normal(0, np.sqrt(1.0 / nin), (nout, nin))
        self.b = np.zeros(nout)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self._x = x
        return x @ self.W.T + self.b

    def backward(self, g):
        self.dW = g.T @ self._x
        self.db = g.sum(axis=0)
        return g @ self.W

    def params(self):
        return [("W", self.W, self.dW), ("b", self.b, self.db)]


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

@dataclass
class TrainLog:
    epochs: List[int] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    val_auc: List[float] = field(default_factory=list)


class FragilityControlModuleNP:
    """Convolutional block classifier: benign distortion (0) vs manipulation (1)."""

    def __init__(self, config: str = "compact", seed: int = 0):
        if config not in CONFIGS:
            raise ValueError(f"config must be one of {list(CONFIGS)}")
        self.config = config
        channels = CONFIGS[config]
        rng = np.random.default_rng(seed)
        self.layers: List[object] = []
        cin = 1
        for cout in channels:
            self.layers.append(Conv2d(cin, cout, 3, 1, rng))
            self.layers.append(ReLU())
            cin = cout
        self.pool = GlobalAvgPool()
        self.fc = Linear(cin, 1, rng)
        self._opt_state: Dict[int, Dict[str, np.ndarray]] = {}
        self._t = 0

    # -- inference ---------------------------------------------------------
    def logits(self, x: np.ndarray) -> np.ndarray:
        h = x
        for layer in self.layers:
            h = layer.forward(h)
        h = self.pool.forward(h)
        return self.fc.forward(h)[:, 0]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

    # -- training ----------------------------------------------------------
    def _backward(self, dz: np.ndarray) -> None:
        g = self.fc.backward(dz[:, None])
        g = self.pool.backward(g)
        for layer in reversed(self.layers):
            g = layer.backward(g)

    def _all_params(self):
        out = []
        for i, layer in enumerate(self.layers):
            for name, p, gp in layer.params():
                out.append((i, name, p, gp))
        for name, p, gp in self.fc.params():
            out.append((-1, name, p, gp))
        return out

    def _adam_step(self, lr: float, beta1=0.9, beta2=0.999, eps=1e-8,
                   weight_decay: float = 1e-5) -> None:
        self._t += 1
        for idx, (li, name, p, gp) in enumerate(self._all_params()):
            st = self._opt_state.setdefault(idx, {"m": np.zeros_like(p),
                                                  "v": np.zeros_like(p)})
            g = gp + weight_decay * p
            st["m"] = beta1 * st["m"] + (1 - beta1) * g
            st["v"] = beta2 * st["v"] + (1 - beta2) * g * g
            mhat = st["m"] / (1 - beta1 ** self._t)
            vhat = st["v"] / (1 - beta2 ** self._t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
            epochs: int = 12, batch_size: int = 128, lr: float = 3e-3,
            label_smoothing: float = 0.05, seed: int = 0,
            verbose: bool = True) -> TrainLog:
        """Train with BCE + label smoothing and Adam. Returns the training log."""
        rng = np.random.default_rng(seed)
        n = len(y)
        log = TrainLog()
        for ep in range(1, epochs + 1):
            idx = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                xb, yb = X[b], y[b]
                yt = yb * (1 - label_smoothing) + label_smoothing / 2
                z = self.logits(xb)
                pz = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
                # d/dz of BCE(sigmoid(z), yt), averaged over the batch
                dz = (pz - yt) / len(b)
                self._backward(dz)
                self._adam_step(lr)
                eps = 1e-9
                tot += float(-np.sum(yt * np.log(pz + eps)
                                     + (1 - yt) * np.log(1 - pz + eps)))
            log.epochs.append(ep)
            log.train_loss.append(tot / n)
            if X_val is not None:
                pv = self.predict_proba(X_val)
                acc = float(np.mean((pv > 0.5) == (y_val > 0.5)))
                log.val_acc.append(acc)
                log.val_auc.append(roc_auc(y_val, pv))
                if verbose:
                    print(f"  epoch {ep:2d} | loss {log.train_loss[-1]:.4f} "
                          f"| val acc {acc*100:.1f}% | val AUC {log.val_auc[-1]:.4f}")
            elif verbose:
                print(f"  epoch {ep:2d} | loss {log.train_loss[-1]:.4f}")
        return log

    # -- persistence -------------------------------------------------------
    def parameter_count(self) -> int:
        return int(sum(p.size for _, _, p, _ in self._all_params()))

    def state_dict(self) -> Dict[str, np.ndarray]:
        d = {}
        for i, layer in enumerate(self.layers):
            for name, p, _ in layer.params():
                d[f"layer{i}.{name}"] = p
        for name, p, _ in self.fc.params():
            d[f"fc.{name}"] = p
        return d

    def load_state_dict(self, d: Dict[str, np.ndarray]) -> None:
        for i, layer in enumerate(self.layers):
            for name, p, _ in layer.params():
                p[...] = d[f"layer{i}.{name}"]
        for name, p, _ in self.fc.params():
            p[...] = d[f"fc.{name}"]

    def save(self, path: str) -> None:
        np.savez_compressed(path, config=np.array(self.config), **self.state_dict())

    @staticmethod
    def load(path: str) -> "FragilityControlModuleNP":
        z = np.load(path, allow_pickle=False)
        m = FragilityControlModuleNP(config=str(z["config"]))
        m.load_state_dict({k: z[k] for k in z.files if k != "config"})
        return m


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUC (ties handled by average ranks)."""
    y_true = np.asarray(y_true).astype(float)
    score = np.asarray(score, dtype=float)
    n_pos, n_neg = float(np.sum(y_true > 0.5)), float(np.sum(y_true <= 0.5))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    sorted_scores = score[order]
    i = 0
    r = 1
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg = (r + (r + (j - i))) / 2.0
        ranks[order[i:j + 1]] = avg
        r += (j - i + 1)
        i = j + 1
    sum_pos = float(np.sum(ranks[y_true > 0.5]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


if __name__ == "__main__":
    for cfg in CONFIGS:
        m = FragilityControlModuleNP(cfg)
        print(f"{cfg:10s} channels={CONFIGS[cfg]}  parameters={m.parameter_count():,}")
