"""Run: python -m pytest tests/  (or just: python tests/test_features.py)
Checks the from-scratch estimators recover known values on synthetic voices."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.features import estimate_f0, extract_features, glottal_cycles, perturbation_features
from src.synthetic import synth_vowel

SR = 16000


def test_pitch_is_accurate_no_octave_errors():
    rng = np.random.default_rng(0)
    for f0 in (100, 150, 220):
        y = synth_vowel(rng, f0=f0, jitter=0.003, shimmer=0.02, noise=0.01, f0_mod_st=0)
        est, _, _ = estimate_f0(y, SR)
        assert abs(np.median(est[est > 0]) - f0) < 2, f"pitch wrong for {f0} Hz"


def test_jitter_and_shimmer_increase_with_true_perturbation():
    rng = np.random.default_rng(1)
    vals = []
    for jit, sh in ((0.002, 0.02), (0.01, 0.10)):
        y = synth_vowel(rng, f0=150, jitter=jit, shimmer=sh, noise=0.01, f0_mod_st=0)
        f0, _, hop = estimate_f0(y, SR)
        vals.append(perturbation_features(*glottal_cycles(y, SR, f0, hop)))
    assert vals[1]["jitter_local"] > 2 * vals[0]["jitter_local"]
    assert vals[1]["shimmer_local"] > 2 * vals[0]["shimmer_local"]
    # local jitter of iid Gaussian period noise sigma is ~1.13*sigma
    assert 0.008 < vals[1]["jitter_local"] < 0.016


def test_feature_vector_is_complete():
    y = synth_vowel(np.random.default_rng(2))
    f = extract_features(y, SR)
    assert len(f) > 50 and not np.isnan(f["hnr_db"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
