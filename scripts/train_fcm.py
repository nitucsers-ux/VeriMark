"""Train the Fragility Control Module on synthetic benign/malicious pairs.

Full reproduction uses paired FaceForensics++ manipulation examples
(see paper Section 3.6 and notebooks/VeriMark_Colab.ipynb).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.fcm.model import FragilityControlModule


def synthetic_pairs(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    benign, malicious = [], []
    for _ in range(n // 2):
        benign.append(rng.standard_normal((8, 8)) * 5.0 + rng.standard_normal((8, 8)) * 0.3)
        base = rng.standard_normal((8, 8)) * 5.0
        d = rng.standard_normal((8, 8)) * 2.0
        d[:4, :4] *= 3.0
        malicious.append(base + d)
    X = np.concatenate([benign, malicious]).astype(np.float32)
    y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)]).astype(np.float32)
    return X, y


def main(epochs=10, out='results/fcm_trained.pth'):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    X, y = synthetic_pairs()
    X_t = torch.from_numpy(X).unsqueeze(1)
    y_t = torch.from_numpy(y)
    idx = np.random.permutation(len(y))
    split = int(0.8 * len(y))
    train = DataLoader(TensorDataset(X_t[idx[:split]], y_t[idx[:split]]), batch_size=64, shuffle=True)
    val = DataLoader(TensorDataset(X_t[idx[split:]], y_t[idx[split:]]), batch_size=64)

    model = FragilityControlModule().to(device)
    print(f'FCM parameters: {model.count_parameters():,}')
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.BCELoss()

    for ep in range(1, epochs + 1):
        model.train(); tl = 0.0
        for xb, yb in train:
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            loss = crit(model(xb), yb * 0.95 + 0.025)  # label smoothing
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item()
        model.eval(); correct = total = 0
        with torch.no_grad():
            for xb, yb in val:
                pred = (model(xb.to(device)).squeeze(1) > 0.5).float().cpu()
                correct += (pred == yb).sum().item(); total += len(yb)
        print(f'epoch {ep:2d} | loss {tl/len(train):.4f} | val acc {correct/total*100:.1f}%')

    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(model.state_dict(), out)
    print('saved:', out)


if __name__ == '__main__':
    main()
