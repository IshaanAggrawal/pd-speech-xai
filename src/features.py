"""
Acoustic feature extraction for Parkinson's speech analysis.

Everything here is implemented with numpy/scipy so you can read (and explain)
every step. If `praat-parselmouth` is installed you can also compute the
clinical-standard Praat versions of jitter / shimmer / HNR (see
`praat_voice_features`) and compare them with the from-scratch versions.

Why these features? Parkinson's causes *hypokinetic dysarthria*:
  - monopitch           -> low F0 variability          (f0_std_st, f0_range_st)
  - monoloudness        -> low intensity variability   (intensity_std_db)
  - unstable phonation  -> high jitter / shimmer       (jitter_*, shimmer_*)
  - breathy / hoarse    -> low harmonics-to-noise      (hnr_db)
  - imprecise articulation -> changes in spectral envelope (MFCCs + deltas)
  - pauses / hesitations -> lower voiced fraction      (voiced_fraction)
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
from scipy.fft import dct
from scipy.io import wavfile

TARGET_SR = 16000


# --------------------------------------------------------------------------- #
# Audio I/O
# --------------------------------------------------------------------------- #
def load_audio(path: str, sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load a wav file as mono float32 in [-1, 1], resampled to `sr`."""
    try:
        import soundfile as sf  # handles more formats if installed
        y, orig_sr = sf.read(path, dtype="float32", always_2d=False)
    except ImportError:
        orig_sr, y = wavfile.read(path)
        if np.issubdtype(y.dtype, np.integer):
            y = y.astype(np.float32) / np.iinfo(y.dtype).max
        y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if orig_sr != sr:
        g = np.gcd(int(orig_sr), int(sr))
        y = signal.resample_poly(y, sr // g, int(orig_sr) // g).astype(np.float32)
    y = y - y.mean()
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak).astype(np.float32), sr


def trim_silence(y: np.ndarray, sr: int, top_db: float = 35.0) -> np.ndarray:
    """Remove leading/trailing silence using a frame-energy threshold."""
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    if len(y) < frame:
        return y
    frames = sliding_window_view(y, frame)[::hop]
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    keep = np.where(db > db.max() - top_db)[0]
    if len(keep) == 0:
        return y
    return y[keep[0] * hop: keep[-1] * hop + frame]


# --------------------------------------------------------------------------- #
# Spectral features (MFCC / log-mel)  -- same maths as librosa, written out
# --------------------------------------------------------------------------- #
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 64,
                   fmin: float = 50.0, fmax: float | None = None) -> np.ndarray:
    """Triangular mel filters, shape (n_mels, n_fft//2 + 1)."""
    fmax = fmax or sr / 2
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    bin_pts = np.floor((n_fft + 1) * _mel_to_hz(mel_pts) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        left, centre, right = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        if centre > left:
            fb[m - 1, left:centre] = (np.arange(left, centre) - left) / (centre - left)
        if right > centre:
            fb[m - 1, centre:right] = (right - np.arange(centre, right)) / (right - centre)
    return fb


def log_mel_spectrogram(y: np.ndarray, sr: int, n_mels: int = 64,
                        win_ms: float = 25, hop_ms: float = 10,
                        n_fft: int = 512) -> np.ndarray:
    """Log-mel spectrogram, shape (n_frames, n_mels)."""
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])            # pre-emphasis
    win, hop = int(win_ms * sr / 1000), int(hop_ms * sr / 1000)
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    frames = sliding_window_view(y, win)[::hop] * np.hamming(win)
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2 / n_fft
    mel = power @ mel_filterbank(sr, n_fft, n_mels).T
    return np.log(mel + 1e-10).astype(np.float32)


def mfcc(y: np.ndarray, sr: int, n_mfcc: int = 13) -> np.ndarray:
    """MFCCs, shape (n_frames, n_mfcc). DCT-II of the log-mel spectrum."""
    return dct(log_mel_spectrogram(y, sr, n_mels=40), type=2, axis=1, norm="ortho")[:, :n_mfcc]


# --------------------------------------------------------------------------- #
# Pitch (F0) by normalised autocorrelation (simplified Boersma 1993 / Praat)
# --------------------------------------------------------------------------- #
def estimate_f0(y: np.ndarray, sr: int, fmin: float = 60, fmax: float = 400,
                frame_s: float = 0.04, hop_s: float = 0.01,
                voicing_threshold: float = 0.45):
    """Return (f0_per_frame [Hz, 0 = unvoiced], periodicity_strength, hop_samples)."""
    win, hop = int(frame_s * sr), int(hop_s * sr)
    if len(y) < win:
        return np.zeros(0), np.zeros(0), hop
    window = np.hanning(win)
    n_fft = 1 << int(np.ceil(np.log2(2 * win)))
    # autocorrelation of the window itself -> corrects the taper bias (Boersma)
    w_ac = np.fft.irfft(np.abs(np.fft.rfft(window, n_fft)) ** 2)[:win]
    w_ac /= w_ac[0]
    lag_min, lag_max = int(sr / fmax), min(int(sr / fmin), win - 2)

    frames = sliding_window_view(y, win)[::hop]
    global_peak = np.max(np.abs(y)) + 1e-9
    f0 = np.zeros(len(frames))
    strength = np.zeros(len(frames))
    for i, fr in enumerate(frames):
        fr = fr - fr.mean()
        if np.max(np.abs(fr)) < 0.05 * global_peak:          # silence
            continue
        ac = np.fft.irfft(np.abs(np.fft.rfft(fr * window, n_fft)) ** 2)[:win]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0] / np.maximum(w_ac, 1e-3)
        seg = ac[lag_min:lag_max]
        # Octave-error guard: a periodic signal also correlates at 2T, 3T...
        # Take the FIRST local peak that is nearly as strong as the best one
        # (plays the role of Praat's "octave cost").
        cand, _ = signal.find_peaks(seg)
        if len(cand) == 0:
            continue
        best = seg[cand].max()
        k = int(cand[np.argmax(seg[cand] >= 0.85 * best)])
        r = float(seg[k])
        if r < voicing_threshold:
            continue
        lag = lag_min + k
        if 0 < k < len(seg) - 1:                               # parabolic refinement
            a, b, c = seg[k - 1], seg[k], seg[k + 1]
            denom = a - 2 * b + c
            if denom != 0:
                lag = lag + 0.5 * (a - c) / denom
        f0[i] = sr / lag
        strength[i] = min(r, 0.9999)
    return f0, strength, hop


# --------------------------------------------------------------------------- #
# Cycle-level perturbation: jitter & shimmer
# --------------------------------------------------------------------------- #
def glottal_cycles(y: np.ndarray, sr: int, f0: np.ndarray, hop: int):
    """Locate one peak per glottal cycle inside voiced regions.
    Returns (periods_s, amplitudes) for *consecutive valid* cycles only."""
    voiced = f0 > 0
    if voiced.sum() < 5:
        return np.array([]), np.array([])
    f0_med = np.median(f0[voiced])
    t0 = 1.0 / f0_med
    # low-pass just above the first few harmonics to make cycle peaks clean
    b, a = signal.butter(4, min(4 * f0_med, 0.45 * sr) / (sr / 2), btype="low")
    yl = signal.filtfilt(b, a, y)
    peaks, _ = signal.find_peaks(yl, distance=max(1, int(0.7 * t0 * sr)))
    # keep peaks that fall in voiced frames
    frame_idx = np.clip(peaks // hop, 0, len(f0) - 1)
    peaks = peaks[voiced[frame_idx]]
    if len(peaks) < 4:
        return np.array([]), np.array([])
    # sub-sample peak position (parabolic fit) -> removes the 1/sr quantisation floor
    inner = (peaks > 0) & (peaks < len(yl) - 1)
    pos = peaks.astype(float)
    a_, b_, c_ = yl[peaks[inner] - 1], yl[peaks[inner]], yl[peaks[inner] + 1]
    den = a_ - 2 * b_ + c_
    pos[inner] += np.where(den != 0, 0.5 * (a_ - c_) / np.where(den != 0, den, 1), 0)
    periods = np.diff(pos) / sr
    amps = np.abs(yl[peaks])
    # Praat-style period factor: discard intervals that are not plausible cycles
    local_t0 = 1.0 / np.maximum(f0[np.clip(peaks[:-1] // hop, 0, len(f0) - 1)], 1e-3)
    ok = (periods > 0.7 * local_t0) & (periods < 1.3 * local_t0)
    return periods[ok], amps[:-1][ok]


def _ppq(x: np.ndarray, k: int) -> float:
    """Average absolute deviation from a k-point moving average, relative to mean."""
    if len(x) < k + 1:
        return np.nan
    smooth = np.convolve(x, np.ones(k) / k, mode="valid")
    centre = x[k // 2: k // 2 + len(smooth)]
    return float(np.mean(np.abs(centre - smooth)) / np.mean(x))


def perturbation_features(periods: np.ndarray, amps: np.ndarray) -> dict:
    out = {k: np.nan for k in ["jitter_local", "jitter_rap", "jitter_ppq5",
                               "shimmer_local", "shimmer_db", "shimmer_apq3", "shimmer_apq5"]}
    if len(periods) < 6:
        return out
    out["jitter_local"] = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods))
    out["jitter_rap"] = _ppq(periods, 3)
    out["jitter_ppq5"] = _ppq(periods, 5)
    a = np.maximum(amps, 1e-6)
    out["shimmer_local"] = float(np.mean(np.abs(np.diff(a))) / np.mean(a))
    out["shimmer_db"] = float(np.mean(np.abs(20 * np.log10(a[1:] / a[:-1]))))
    out["shimmer_apq3"] = _ppq(a, 3)
    out["shimmer_apq5"] = _ppq(a, 5)
    return out


# --------------------------------------------------------------------------- #
# One call -> one feature vector per recording
# --------------------------------------------------------------------------- #
def extract_features(y: np.ndarray, sr: int) -> dict:
    """Interpretable feature vector (~75 features) for one recording."""
    y = trim_silence(y, sr)
    feats: dict[str, float] = {"duration_s": len(y) / sr}

    # --- prosody: pitch ---
    f0, strength, hop = estimate_f0(y, sr)
    voiced = f0 > 0
    feats["voiced_fraction"] = float(voiced.mean()) if len(f0) else 0.0
    if voiced.sum() >= 3:
        st = 12 * np.log2(f0[voiced] / np.median(f0[voiced]))     # semitones re. median
        feats["f0_mean_hz"] = float(f0[voiced].mean())
        feats["f0_std_st"] = float(st.std())
        feats["f0_range_st"] = float(np.percentile(st, 95) - np.percentile(st, 5))
        r = strength[voiced]
        feats["hnr_db"] = float(np.mean(10 * np.log10(r / (1 - r))))
    else:
        feats.update(f0_mean_hz=np.nan, f0_std_st=np.nan, f0_range_st=np.nan, hnr_db=np.nan)

    # --- prosody: loudness ---
    frame = int(0.025 * sr)
    if len(y) >= frame:
        fr = sliding_window_view(y, frame)[::hop]
        db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
        loud = db[db > db.max() - 30]
        feats["intensity_std_db"] = float(loud.std())
    else:
        feats["intensity_std_db"] = np.nan

    # --- phonation: jitter / shimmer ---
    periods, amps = glottal_cycles(y, sr, f0, hop)
    feats.update(perturbation_features(periods, amps))

    # --- articulation: MFCC statistics ---
    m = mfcc(y, sr, 13)
    d = np.gradient(m, axis=0) if len(m) > 2 else np.zeros_like(m)
    for i in range(m.shape[1]):
        feats[f"mfcc{i}_mean"] = float(m[:, i].mean())
        feats[f"mfcc{i}_std"] = float(m[:, i].std())
        feats[f"dmfcc{i}_std"] = float(d[:, i].std())

    # --- spectral shape ---
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    p = spec / (spec.sum() + 1e-12)
    feats["spectral_centroid_hz"] = float((freqs * p).sum())
    feats["spectral_entropy"] = float(-(p * np.log2(p + 1e-12)).sum() / np.log2(len(p)))
    return feats


def praat_voice_features(path: str) -> dict:
    """Clinical-standard jitter/shimmer/HNR via Praat (needs praat-parselmouth).
    Parameters follow the Praat manual defaults used in most PD papers."""
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(path)
    pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    return {
        "praat_jitter_local": call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3),
        "praat_jitter_rap": call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3),
        "praat_jitter_ppq5": call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3),
        "praat_shimmer_local": call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "praat_shimmer_apq3": call([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "praat_shimmer_apq5": call([snd, pp], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "praat_hnr_db": call(harm, "Get mean", 0, 0),
    }
