"""
Step 3 - severity assessment: predict UPDRS from voice (UCI Telemonitoring).

Two evaluation protocols, because they answer different questions:
  subject  : can we score a NEW patient we have never seen?   (GroupKFold)
  temporal : can we TRACK a known patient over time?          (first 70% -> last 30%)

  python scripts/03_train_severity.py --data data/parkinsons_updrs.data --target motor_UPDRS
  python scripts/03_train_severity.py --demo
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import UCI_FEATURES, load_uci_telemonitoring
from src.evaluate import make_model, subject_cv_regress, summarise, temporal_split_regress
from src.explain import global_importance
from src.synthetic import make_synthetic_telemonitoring


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/parkinsons_updrs.data")
    ap.add_argument("--target", default="motor_UPDRS", choices=["motor_UPDRS", "total_UPDRS"])
    ap.add_argument("--model", default="rf", choices=["rf", "hgb", "xgb", "logreg"])
    ap.add_argument("--with-demographics", action="store_true", help="add age and sex")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="results/severity")
    a = ap.parse_args()

    if a.demo:
        Path("data").mkdir(exist_ok=True)
        a.data = make_synthetic_telemonitoring("data/synthetic_updrs.csv")
    df = load_uci_telemonitoring(a.data)
    cols = UCI_FEATURES + (["age", "sex"] if a.with_demographics else [])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    y, g = df[a.target].values, df["subject#"].values
    print(f"{len(df)} recordings from {df['subject#'].nunique()} patients; target={a.target} "
          f"(mean {y.mean():.1f}, sd {y.std():.1f})")

    model = make_model(a.model, task="regression")
    oof, folds = subject_cv_regress(df[cols], y, g, model)
    folds.to_csv(out / "subject_cv_folds.csv", index=False)
    print("\n[subject split] unseen patients:\n" + summarise(folds).to_string())

    temp, fitted = temporal_split_regress(df, cols, a.target, model)
    pd.Series(temp).to_csv(out / "temporal_split.csv")
    print("\n[temporal split] known patients, future visits:\n"
          + pd.Series(temp).round(3).to_string())

    # Plot 1: Side-by-side Pred vs True for Subject-wise CV and Temporal Split
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    
    # Subject-wise
    lim_subj = [min(y.min(), oof.min()), max(y.max(), oof.max())]
    axes[0].scatter(y, oof, s=8, alpha=0.35, color="#1f77b4", edgecolors="none")
    axes[0].plot(lim_subj, lim_subj, "k--", lw=1.2, alpha=0.8)
    axes[0].set_xlabel(f"True {a.target}", fontsize=11)
    axes[0].set_ylabel(f"Predicted {a.target}", fontsize=11)
    s_summary = summarise(folds)
    mae_mean, r2_mean = s_summary.loc["mae", "mean"], s_summary.loc["r2", "mean"]
    axes[0].set_title(f"Subject Split (Unseen Patients)\nMAE: {mae_mean:.2f} | R²: {r2_mean:.2f}", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Temporal split
    if hasattr(fitted, "fitted_predictions_"):
        yte, pred_temp, te_df = fitted.fitted_predictions_
        lim_temp = [min(yte.min(), pred_temp.min()), max(yte.max(), pred_temp.max())]
        axes[1].scatter(yte, pred_temp, s=8, alpha=0.35, color="#2ca02c", edgecolors="none")
        axes[1].plot(lim_temp, lim_temp, "k--", lw=1.2, alpha=0.8)
        axes[1].set_xlabel(f"True {a.target}", fontsize=11)
        axes[1].set_ylabel(f"Predicted {a.target}", fontsize=11)
        axes[1].set_title(f"Temporal Split (Tracking Known Patients)\nMAE: {temp['mae']:.2f} | R²: {temp['r2']:.2f}", fontsize=11, fontweight="bold")
        axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out / "pred_vs_true_comparison.png", dpi=200)
    plt.savefig(out / "pred_vs_true.png", dpi=150)
    plt.close()

    # Plot 2: Longitudinal patient trajectory example
    if hasattr(fitted, "fitted_predictions_"):
        yte, pred_temp, te_df = fitted.fitted_predictions_
        te_df = te_df.copy()
        te_df["y_true"] = yte
        te_df["y_pred"] = pred_temp
        sample_subs = te_df["subject#"].unique()[:3]
        
        fig, axes = plt.subplots(1, len(sample_subs), figsize=(12, 3.8), sharey=True)
        if len(sample_subs) == 1:
            axes = [axes]
        for ax, sub_id in zip(axes, sample_subs):
            sub_data = te_df[te_df["subject#"] == sub_id].sort_values("test_time")
            ax.plot(sub_data["test_time"], sub_data["y_true"], "o-", color="#1f77b4", label="True UPDRS", ms=4, lw=1.5)
            ax.plot(sub_data["test_time"], sub_data["y_pred"], "s--", color="#d62728", label="Predicted", ms=4, lw=1.5)
            ax.set_title(f"Patient #{sub_id} Telemonitoring", fontsize=11, fontweight="bold")
            ax.set_xlabel("Test Time (Days)", fontsize=10)
            if ax == axes[0]:
                ax.set_ylabel(a.target, fontsize=10)
            ax.legend(frameon=True, fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(out / "longitudinal_tracking_samples.png", dpi=200)
        plt.close()

    imp = global_importance(make_model(a.model, task="regression").fit(df[cols], y),
                            df[cols], y, out / "explain", task="regression")
    print(f"\nTop features:\n{imp.head(8).round(4).to_string()}\nall outputs in {out}/")


if __name__ == "__main__":
    main()
