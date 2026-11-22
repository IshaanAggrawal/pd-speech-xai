"""
Subject-wise evaluation.

THE most important design decision in this project: every split is done by
SPEAKER, never by recording. The same person contributes many recordings; if
some go to train and some to test, the model can recognise the *voice* rather
than the *disease* and accuracy is inflated (often to 95-100%). Many public
notebooks on these datasets make exactly this mistake.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def make_model(name: str, task: str = "classification", seed: int = 0):
    """Model factory. Preprocessing lives inside the Pipeline so scaling /
    imputation statistics are learned on the training fold only (no leakage)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    clf = task == "classification"
    if name == "xgb":
        import xgboost as xgb
        est = (xgb.XGBClassifier if clf else xgb.XGBRegressor)(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=seed, n_jobs=-1)
        return make_pipeline(SimpleImputer(strategy="median"), est)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        est = (RandomForestClassifier(class_weight="balanced", n_estimators=500,
                                      min_samples_leaf=2, random_state=seed, n_jobs=-1)
               if clf else RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                                 random_state=seed, n_jobs=-1))
        return make_pipeline(SimpleImputer(strategy="median"), est)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        est = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(
            max_depth=4, learning_rate=0.05, max_iter=300, random_state=seed)
        return make_pipeline(SimpleImputer(strategy="median"), est)
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression, Ridge
        est = (LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
               if clf else Ridge(alpha=1.0))
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
    raise ValueError(f"Unknown model {name}")


def _binary_metrics(y_true, prob, thr=0.5) -> dict:
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def subject_cv_classify(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, model,
                        n_splits: int = 5, seed: int = 0):
    """Stratified, speaker-grouped K-fold.

    Returns
      oof      : DataFrame with out-of-fold probability per recording
      metrics  : DataFrame, one row per fold, at recording AND speaker level
    Speaker-level = average the probabilities of all of a speaker's recordings,
    which mirrors how a clinician would use the tool (one decision per person).
    """
    n_speakers_min = pd.Series(y).groupby(groups).first().value_counts().min()
    n_splits = int(min(n_splits, n_speakers_min))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        assert not set(groups[tr]) & set(groups[te]), "speaker leakage!"
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        fold_id[te] = k
        rec = _binary_metrics(y[te], oof[te])
        spk = (pd.DataFrame({"g": groups[te], "y": y[te], "p": oof[te]})
               .groupby("g").agg(y=("y", "first"), p=("p", "mean")))
        sp = _binary_metrics(spk["y"].values, spk["p"].values)
        rows.append({"fold": k, **{f"rec_{a}": b for a, b in rec.items()},
                     **{f"spk_{a}": b for a, b in sp.items()}})
    oof_df = pd.DataFrame({"group": groups, "y": y, "prob": oof, "fold": fold_id})
    return oof_df, pd.DataFrame(rows)


def subject_cv_regress(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, model,
                       n_splits: int = 5):
    """Patient-grouped K-fold for UPDRS regression, with a mean-predictor
    baseline so you can see whether the model actually beats 'guess the average'."""
    cv = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    oof = np.full(len(y), np.nan)
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
        base = np.full(len(te), y[tr].mean())
        rows.append({"fold": k,
                     "mae": mean_absolute_error(y[te], oof[te]),
                     "rmse": float(np.sqrt(mean_squared_error(y[te], oof[te]))),
                     "r2": r2_score(y[te], oof[te]),
                     "baseline_mae": mean_absolute_error(y[te], base)})
    return oof, pd.DataFrame(rows)


def temporal_split_regress(df: pd.DataFrame, feature_cols: list[str], target: str,
                           model, train_frac: float = 0.7):
    """Personalised monitoring: for EVERY patient, train on the first 70% of
    their recordings (by test_time) and predict the later 30%.
    This is the real telemonitoring use case -- tracking a known patient --
    and it answers a different question from the cross-patient split."""
    tr_idx, te_idx = [], []
    for _, g in df.sort_values("test_time").groupby("subject#"):
        cut = int(len(g) * train_frac)
        tr_idx += list(g.index[:cut])
        te_idx += list(g.index[cut:])
    Xtr, Xte = df.loc[tr_idx, feature_cols], df.loc[te_idx, feature_cols]
    ytr, yte = df.loc[tr_idx, target].values, df.loc[te_idx, target].values
    m = clone(model).fit(Xtr, ytr)
    pred = m.predict(Xte)
    res = {"mae": mean_absolute_error(yte, pred),
           "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
           "r2": r2_score(yte, pred),
           "baseline_mae": mean_absolute_error(yte, np.full(len(yte), ytr.mean()))}
    m.fitted_predictions_ = (yte, pred, df.loc[te_idx])
    return res, m


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """mean ± std across folds -- always report the spread, not one lucky split."""
    num = metrics.drop(columns=["fold"])
    return pd.DataFrame({"mean": num.mean(), "std": num.std()}).round(3)
