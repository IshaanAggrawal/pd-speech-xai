"""
Step 4 - spectrogram CNN with speaker-wise CV, then Grad-CAM explanations.

  python scripts/04_train_cnn_gradcam.py --data-root "data/Italian Parkinson's Voice and speech" --task vowel_a
  python scripts/04_train_cnn_gradcam.py --demo --epochs 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from src.cnn import N_FRAMES, N_MELS, GradCAM, _fit_length, compute_logmel, predict_recordings, train_model
from src.data import load_manifest, scan_italian_pvs
from src.evaluate import _binary_metrics, summarise
from src.features import _hz_to_mel, _mel_to_hz
from src.synthetic import make_synthetic_pvs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/Italian Parkinson's Voice and speech")
    ap.add_argument("--manifest")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--task", default="", help="e.g. vowel_a or reading")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/cnn")
    a = ap.parse_args()

    if a.demo:
        a.data_root = make_synthetic_pvs("data/synthetic_pvs")
    man = load_manifest(a.manifest) if a.manifest else scan_italian_pvs(a.data_root)
    if a.task:
        man = man[man.task == a.task].reset_index(drop=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print(f"computing log-mels for {len(man)} recordings on {device} ...")
    specs = [compute_logmel(p) for p in man.path]
    y, g = man.label.values.astype(int), man.speaker.values

    n_splits = min(a.folds, pd.Series(y).groupby(g).first().value_counts().min())
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=a.seed)
    oof = np.full(len(y), np.nan)
    rows, model = [], None
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, g)):
        # carve validation SPEAKERS out of the training fold for early stopping
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=a.seed)
        itr, iva = next(inner.split(tr, y[tr], g[tr]))
        tr_i, va_i = tr[itr], tr[iva]
        print(f"fold {k + 1}/{n_splits}: train {len(tr_i)}  val {len(va_i)}  test {len(te)}")
        model, best = train_model([specs[i] for i in tr_i], y[tr_i], [specs[i] for i in va_i], y[va_i],
                                  device=device, epochs=a.epochs, seed=a.seed, verbose=False)
        oof[te] = predict_recordings(model, [specs[i] for i in te], device)
        spk = pd.DataFrame({"g": g[te], "y": y[te], "p": oof[te]}).groupby("g").agg(y=("y", "first"), p=("p", "mean"))
        rec, sp = _binary_metrics(y[te], oof[te]), _binary_metrics(spk.y.values, spk.p.values)
        rows.append({"fold": k, **{f"rec_{m}": v for m, v in rec.items()}, **{f"spk_{m}": v for m, v in sp.items()}})
        print(f"   best val AUC {best:.3f} | test speaker AUC {sp['auc']:.3f}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "cv_metrics.csv", index=False)
    pd.DataFrame({"path": man.path, "speaker": g, "y": y, "prob": oof}).to_csv(out / "oof.csv", index=False)
    print("\n" + summarise(metrics).to_string())

    # ---- Grad-CAM on the last fold's test recordings ----
    cam = GradCAM(model)
    centres = _mel_to_hz(np.linspace(_hz_to_mel(50), _hz_to_mel(8000), N_MELS + 2))[1:-1]
    profiles = {0: [], 1: []}
    shown = {0: 0, 1: 0}
    for i in te:
        x = torch.from_numpy(_fit_length(specs[i], N_FRAMES, None).T[None, None].copy()).to(device)
        heat, prob = cam(x)
        profiles[y[i]].append(heat[0].mean(axis=1))             # importance per mel band
        if shown[y[i]] < 3:
            fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
            ax[0].imshow(x[0, 0].cpu().numpy(), aspect="auto", origin="lower", cmap="magma")
            ax[0].set_title(f"{'PD' if y[i] else 'HC'} | p(PD)={prob[0]:.2f} | {Path(man.path[i]).name}")
            ax[1].imshow(x[0, 0].cpu().numpy(), aspect="auto", origin="lower", cmap="gray")
            ax[1].imshow(heat[0], aspect="auto", origin="lower", cmap="jet", alpha=0.45)
            ax[1].set_xlabel("frame (10 ms)"); ax[0].set_ylabel("mel band"); ax[1].set_ylabel("mel band")
            plt.tight_layout(); plt.savefig(out / f"gradcam_{'PD' if y[i] else 'HC'}_{shown[y[i]]}.png", dpi=130)
            plt.close(); shown[y[i]] += 1

    plt.figure(figsize=(6, 3.5))
    for lab, name in [(1, "PD"), (0, "HC")]:
        if profiles[lab]:
            plt.plot(centres, np.mean(profiles[lab], 0), label=name)
    plt.xscale("log"); plt.xlabel("frequency (Hz)"); plt.ylabel("mean Grad-CAM")
    plt.title("Which frequency bands drive the CNN?"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "gradcam_band_profile.png", dpi=150); plt.close()
    torch.save(model.state_dict(), out / "cnn_last_fold.pt")
    print(f"Grad-CAM figures and model saved in {out}/")


if __name__ == "__main__":
    main()
