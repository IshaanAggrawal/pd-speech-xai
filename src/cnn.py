"""
Deep-learning branch: CNN on log-mel spectrograms + Grad-CAM.

Why both a feature model AND a CNN?
  - Feature model (XGBoost + SHAP): explanations in clinical vocabulary
    ("jitter is high"), works with little data.
  - CNN: learns patterns we did not hand-design; Grad-CAM shows WHERE in
    time and frequency the evidence is (e.g. voice onsets, high bands = breathiness).
Comparing what the two explanations point at is itself a nice result.

Requires: torch  (pip install torch)
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .features import load_audio, log_mel_spectrogram, trim_silence

N_MELS = 64
N_FRAMES = 300          # 3 s at a 10 ms hop


def compute_logmel(path: str, sr: int = 16000) -> np.ndarray:
    """(T, N_MELS) log-mel with per-utterance mean/variance normalisation.
    CMVN removes microphone/channel offsets -- otherwise a CNN can learn the
    recording setup (if PD and controls were recorded differently)."""
    y, sr = load_audio(path, sr)
    s = log_mel_spectrogram(trim_silence(y, sr), sr, n_mels=N_MELS)
    return ((s - s.mean(0)) / (s.std(0) + 1e-5)).astype(np.float32)


def _fit_length(s: np.ndarray, n: int, start: int | None) -> np.ndarray:
    if len(s) < n:
        s = np.pad(s, ((0, n - len(s)), (0, 0)), mode="wrap")
    if start is None:                                   # centre crop
        start = (len(s) - n) // 2
    return s[start:start + n]


class SpecDataset(Dataset):
    def __init__(self, specs, labels, train: bool, n_frames: int = N_FRAMES, seed: int = 0):
        self.specs, self.labels, self.train, self.n = specs, np.asarray(labels, np.float32), train, n_frames
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, i):
        s = self.specs[i]
        start = None
        if self.train and len(s) > self.n:
            start = int(self.rng.integers(0, len(s) - self.n + 1))
        x = _fit_length(s, self.n, start).copy()
        if self.train:                                  # light SpecAugment
            f = int(self.rng.integers(0, 8)); f0 = int(self.rng.integers(0, N_MELS - f))
            x[:, f0:f0 + f] = 0
            t = int(self.rng.integers(0, 30)); t0 = int(self.rng.integers(0, self.n - t))
            x[t0:t0 + t, :] = 0
        return torch.from_numpy(np.ascontiguousarray(x.T[None])), torch.tensor(self.labels[i])   # (1, mels, T)


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SpecCNN(nn.Module):
    """4 conv blocks (16-32-64-128) -> global average pool -> 1 logit. ~0.3M params:
    small on purpose, these datasets have only tens of speakers."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        chans = [1, 16, 32, 64, 128]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [_block(a, b), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.cam_layer = self.features[-2]              # last conv block (before its pool)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(chans[-1], 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) for a single-logit model.
    cam = ReLU( sum_c  mean_{h,w}(d logit / d A_c) * A_c )"""

    def __init__(self, model: SpecCNN):
        self.model = model
        self.acts = self.grads = None
        model.cam_layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inp, out):
        self.acts = out
        if out.requires_grad:                       # skip during torch.no_grad() inference
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor):
        self.model.eval()
        logit = self.model(x)
        self.model.zero_grad()
        logit.sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu().numpy(), torch.sigmoid(logit).detach().cpu().numpy()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_recordings(model, specs, device, n_frames: int = N_FRAMES) -> np.ndarray:
    """Recording-level probability = mean over overlapping 3-s crops."""
    model.eval()
    probs = []
    for s in specs:
        s = s if len(s) >= n_frames else _fit_length(s, n_frames, 0)
        starts = list(range(0, len(s) - n_frames + 1, n_frames // 2)) or [0]
        crops = np.stack([s[a:a + n_frames].T[None] for a in starts])
        p = torch.sigmoid(model(torch.from_numpy(crops).to(device))).mean().item()
        probs.append(p)
    return np.array(probs)


def train_model(tr_specs, y_tr, va_specs, y_va, device="cpu", epochs=40, lr=1e-3,
                batch_size=16, patience=8, seed=0, verbose=True):
    set_seed(seed)
    model = SpecCNN().to(device)
    pos = max(1.0, float(np.sum(y_tr == 1)))
    neg = max(1.0, float(np.sum(y_tr == 0)))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(SpecDataset(tr_specs, y_tr, train=True, seed=seed),
                    batch_size=batch_size, shuffle=True, drop_last=len(tr_specs) > batch_size)

    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        sched.step()
        p_va = predict_recordings(model, va_specs, device)
        auc = roc_auc_score(y_va, p_va) if len(np.unique(y_va)) > 1 else 0.5
        if verbose:
            print(f"  epoch {ep + 1:3d}  loss {total / len(dl.dataset):.4f}  val AUC {auc:.3f}")
        if auc > best_auc + 1e-4:
            best_auc, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_auc
