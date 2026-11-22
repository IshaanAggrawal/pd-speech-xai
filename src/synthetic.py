"""
Synthetic data ONLY for smoke-testing the pipeline before you download the real
datasets. Results on synthetic data mean nothing -- never report them.

Synthetic 'PD' voices get more jitter, more shimmer, more breath noise and a
flatter pitch contour (the textbook hypokinetic-dysarthria pattern), so you can
check the pipeline recovers those features as most important.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile


def synth_vowel(rng, sr=16000, dur=2.0, f0=140.0, jitter=0.005, shimmer=0.03,
                noise=0.02, f0_mod_st=1.5):
    """Glottal pulse train -> 3 formant resonators (/a/-like) + noise."""
    from scipy import signal
    n = int(sr * dur)
    y = np.zeros(n)
    t = 0.0
    slow = f0_mod_st * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * np.arange(n) / sr)  # intonation
    idx = np.arange(n)
    width = 0.0004 * sr                               # smooth ~0.4 ms glottal pulse
    while t < n - 1:
        i = int(t)
        lo, hi = max(0, i - 12), min(n, i + 13)
        amp = 1.0 + shimmer * rng.standard_normal()
        y[lo:hi] += amp * np.exp(-0.5 * ((idx[lo:hi] - t) / width) ** 2)   # fractional position
        f_now = f0 * 2 ** (slow[i] / 12)
        t += sr / f_now * (1 + jitter * rng.standard_normal())
    for fc, bw in [(700, 110), (1220, 120), (2600, 160)]:          # formants of /a/
        r = np.exp(-np.pi * bw / sr)
        b, a = [1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / sr), r * r]
        y = y + 0.6 * signal.lfilter(b, a, y)
    y = y / (np.abs(y).max() + 1e-9)
    y = y + noise * rng.standard_normal(n)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def make_synthetic_pvs(root: str, n_pd=12, n_hc=12, recs_per_speaker=4, seed=0) -> str:
    """Write a folder tree that mimics the Italian PVS layout."""
    rng = np.random.default_rng(seed)
    root_p = Path(root)
    groups = [("28 People with Parkinson's disease", 1, n_pd),
              ("22 Elderly Healthy Control", 0, n_hc)]
    for folder, is_pd, n in groups:
        for s in range(n):
            spk_dir = root_p / folder / f"Speaker{is_pd}{s:02d}"
            spk_dir.mkdir(parents=True, exist_ok=True)
            f0 = rng.uniform(110, 210)
            spk_jit = rng.uniform(0.004, 0.012) if is_pd else rng.uniform(0.002, 0.009)
            spk_shim = rng.uniform(0.04, 0.10) if is_pd else rng.uniform(0.02, 0.07)
            spk_noise = rng.uniform(0.02, 0.05) if is_pd else rng.uniform(0.01, 0.04)
            spk_mod = rng.uniform(0.3, 1.5) if is_pd else rng.uniform(0.8, 2.5)
            for r in range(recs_per_speaker):
                y = synth_vowel(
                    rng, f0=f0,
                    # overlapping ranges on purpose: real PD vs HC is NOT cleanly separable
                    jitter=spk_jit * rng.uniform(0.9, 1.1),
                    shimmer=spk_shim * rng.uniform(0.9, 1.1),
                    noise=spk_noise * rng.uniform(0.9, 1.1),
                    f0_mod_st=spk_mod * rng.uniform(0.8, 1.2))
                wavfile.write(spk_dir / f"VA{r + 1}{spk_dir.name}.wav", 16000,
                              (y * 32767).astype(np.int16))
    return str(root_p)


def make_synthetic_telemonitoring(path: str, n_subjects=30, recs=60, seed=0) -> str:
    """CSV with the same columns as parkinsons_updrs.data."""
    from .data import UCI_FEATURES
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_subjects + 1):
        base = rng.uniform(8, 35)
        slope = rng.uniform(0, 0.03)
        offs = rng.normal(0, 1, len(UCI_FEATURES))   # speaker identity
        for r in range(recs):
            tt = r * 3.0
            motor = base + slope * tt + rng.normal(0, 1.5)
            z = offs + 0.05 * (motor - 20) + rng.normal(0, 0.5, len(UCI_FEATURES))
            row = {"subject#": s, "age": rng.integers(50, 80), "sex": rng.integers(0, 2),
                   "test_time": tt, "motor_UPDRS": motor, "total_UPDRS": motor * 1.3 + 3}
            row.update({f: float(np.exp(v * 0.3 - 4)) for f, v in zip(UCI_FEATURES, z)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
