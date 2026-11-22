"""
Step 2 - PD vs healthy classification with speaker-wise CV + SHAP explanations.

  python scripts/02_train_detection.py --features data/features.csv --model xgb
  python scripts/02_train_detection.py --features data/features.csv --compare
"""
import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc

from src.evaluate import make_model, subject_cv_classify, summarise
from src.explain import explain_speaker, global_importance

META = ["path", "speaker", "label", "task"]
# duration depends on how the recording was cut, not on the voice -> excluded by default
EXCLUDE = ["duration_s"]


def plot_roc_curves(oof_dict, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    palette = {"rf": "#1f77b4", "xgb": "#ff7f0e", "hgb": "#2ca02c", "logreg": "#d62728"}

    for name, oof in oof_dict.items():
        color = palette.get(name, None)
        # Recording level
        fpr_rec, tpr_rec, _ = roc_curve(oof["y"], oof["prob"])
        auc_rec = auc(fpr_rec, tpr_rec)
        axes[0].plot(fpr_rec, tpr_rec, label=f"{name.upper()} (AUC = {auc_rec:.3f})", color=color, lw=2)

        # Speaker level
        spk = oof.groupby("group").agg(y=("y", "first"), p=("prob", "mean"))
        fpr_spk, tpr_spk, _ = roc_curve(spk["y"], spk["p"])
        auc_spk = auc(fpr_spk, tpr_spk)
        axes[1].plot(fpr_spk, tpr_spk, label=f"{name.upper()} (AUC = {auc_spk:.3f})", color=color, lw=2)

    for i, title in enumerate(["Recording-Level ROC Curves", "Speaker-Level ROC Curves (Clinical Decision)"]):
        axes[i].plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7)
        axes[i].set_xlim([-0.02, 1.02])
        axes[i].set_ylim([-0.02, 1.05])
        axes[i].set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
        axes[i].set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
        axes[i].set_title(title, fontsize=12, fontweight="bold")
        axes[i].legend(loc="lower right", frameon=True)
        axes[i].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves_comparison.png", dpi=200)
    plt.close()


def plot_confusion_matrices(oof, best_name, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # Recording-level
    y_rec = oof["y"].values
    pred_rec = (oof["prob"].values >= 0.5).astype(int)
    cm_rec = confusion_matrix(y_rec, pred_rec)

    # Speaker-level
    spk = oof.groupby("group").agg(y=("y", "first"), p=("prob", "mean"))
    y_spk = spk["y"].values
    pred_spk = (spk["p"].values >= 0.5).astype(int)
    cm_spk = confusion_matrix(y_spk, pred_spk)

    labels = ["Healthy Control", "Parkinson's"]

    for ax, cm, title in zip(axes, [cm_rec, cm_spk],
                             [f"Recording-Level Confusion Matrix ({best_name.upper()})",
                              f"Speaker-Level Confusion Matrix ({best_name.upper()})"]):
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(title, fontsize=11, fontweight="bold")
        tick_marks = np.arange(len(labels))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(labels, fontsize=10)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                pct = val / cm[i].sum() * 100
                ax.text(j, i, f"{val}\n({pct:.1f}%)",
                        ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=11)

        ax.set_ylabel("True Diagnosis", fontsize=11)
        ax.set_xlabel("Predicted Diagnosis", fontsize=11)

    plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{best_name}.png", dpi=200)
    plt.close()


def plot_model_comparison(res_df, out_dir):
    # Parse mean values from summary dataframe
    metrics_to_plot = ["spk_auc", "spk_balanced_accuracy", "spk_f1", "rec_auc"]
    labels = ["Speaker AUC", "Speaker Bal. Acc", "Speaker F1", "Recording AUC"]
    
    clean_metrics = [m for m in metrics_to_plot if m in res_df.index]
    if not clean_metrics:
        return

    data = {}
    for col in res_df.columns:
        vals = []
        for m in clean_metrics:
            val_str = str(res_df.loc[m, col]).split("±")[0].strip()
            try:
                vals.append(float(val_str))
            except ValueError:
                vals.append(0.0)
        data[col.upper()] = vals

    x = np.arange(len(clean_metrics))
    width = 0.8 / len(data)

    plt.figure(figsize=(9, 5))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for idx, (model_name, vals) in enumerate(data.items()):
        plt.bar(x + idx * width - 0.4 + width / 2, vals, width, label=model_name,
                color=palette[idx % len(palette)], alpha=0.9, edgecolor="black", linewidth=0.5)

    plt.ylabel("Score", fontsize=11)
    plt.title("Cross-Validated Model Performance Comparison", fontsize=13, fontweight="bold")
    plt.xticks(x + width * (len(data) - 1) / 2, [labels[metrics_to_plot.index(m)] for m in clean_metrics], fontsize=11)
    plt.ylim([0.4, 1.05])
    plt.legend(frameon=True, fontsize=10)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison_bar.png", dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.csv")
    ap.add_argument("--model", default="rf", choices=["rf", "hgb", "xgb", "logreg"])
    ap.add_argument("--compare", action="store_true", help="run every available model")
    ap.add_argument("--task", default="", help="only use recordings of this task, e.g. vowel_a")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/detection")
    a = ap.parse_args()

    df = pd.read_csv(a.features)
    if a.task:
        df = df[df["task"] == a.task].reset_index(drop=True)
    feat_cols = [c for c in df.columns if c not in META + EXCLUDE]
    X, y, g = df[feat_cols], df["label"].values.astype(int), df["speaker"].values
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} recordings, {len(set(g))} speakers, {len(feat_cols)} features")

    models = [a.model]
    if a.compare:
        models = ["rf", "hgb", "logreg"] + (["xgb"] if importlib.util.find_spec("xgboost") else [])

    table = {}
    oof_dict = {}
    for name in models:
        oof, metrics = subject_cv_classify(X, y, g, make_model(name, seed=a.seed), a.splits, a.seed)
        s = summarise(metrics)
        table[name] = s["mean"].map("{:.3f}".format) + " ± " + s["std"].map("{:.3f}".format)
        metrics.to_csv(out / f"cv_metrics_{name}.csv", index=False)
        oof.to_csv(out / f"oof_{name}.csv", index=False)
        oof_dict[name] = oof

    res = pd.DataFrame(table)
    res.to_csv(out / "summary.csv")
    print("\nSpeaker-wise CV (mean ± std over folds). 'spk_' = one decision per speaker:\n")
    print(res.to_string())

    # Generate comparative plots
    plot_roc_curves(oof_dict, out)
    plot_model_comparison(res, out)

    # Best model based on speaker-level AUC
    best = a.model if not a.compare else res.loc["spk_auc"].str[:5].astype(float).idxmax()
    plot_confusion_matrices(oof_dict[best], best, out)

    # explanations of a model trained on all data (used for interpretation, not for scoring)
    final = make_model(best, seed=a.seed).fit(X, y)
    imp = global_importance(final, X, y, out / "explain")
    print(f"\nTop 10 features ({best}):\n{imp.head(10).round(4).to_string()}")

    shap_csv = out / "explain" / "shap_values.csv"
    if shap_csv.exists():
        sv = pd.read_csv(shap_csv, index_col=0)
        oof = pd.read_csv(out / f"oof_{best}.csv")
        top_pd = (oof[oof.y == 1].groupby("group")["prob"].mean().sort_values(ascending=False).index[:3])
        rows = []
        for spk in top_pd:
            for feat, val in explain_speaker(sv, df["speaker"], spk).items():
                rows.append({"speaker": spk, "feature": feat, "mean_shap": val})
        pd.DataFrame(rows).to_csv(out / "explain" / "speaker_explanations.csv", index=False)
        print("per-speaker explanations -> explain/speaker_explanations.csv")
    print(f"\nall outputs in {out}/")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
