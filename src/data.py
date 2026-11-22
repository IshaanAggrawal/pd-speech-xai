"""
Dataset loaders.

1. Italian Parkinson's Voice and Speech (IEEE DataPort / Kaggle mirrors)
   Folder layout after unzipping (names vary slightly between mirrors):
       <root>/
         28 People with Parkinson's disease/<Speaker Name>/*.wav
         22 Elderly Healthy Control/<Speaker Name>/*.wav
         15 Young Healthy Control/<Speaker Name>/*.wav
   File-name prefixes encode the task, e.g. VA* = sustained vowel /a/,
   B1/B2 = reading passage, FB = phonetically balanced phrases, PR = sentences.
   -> `scan_italian_pvs(root)`

2. Any other dataset: give a CSV manifest with columns  path,speaker,label[,task]
   -> `load_manifest(csv)`

3. UCI Parkinson's Telemonitoring (severity / UPDRS regression)
   File: parkinsons_updrs.data (CSV with header). 42 early-stage PD patients,
   ~5,875 voice recordings over 6 months, targets motor_UPDRS / total_UPDRS.
   -> `load_uci_telemonitoring(path)`
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

AUDIO_EXT = {".wav", ".flac"}

TASK_PREFIXES = [  # longest first so "VA1" doesn't match "V"
    ("VA", "vowel_a"), ("VE", "vowel_e"), ("VI", "vowel_i"), ("VO", "vowel_o"), ("VU", "vowel_u"),
    ("B1", "reading"), ("B2", "reading"), ("FB", "phrases"), ("PR", "sentences"),
    ("D1", "syllables"), ("D2", "syllables"),
]


def _task_from_name(name: str) -> str:
    up = name.upper()
    for prefix, task in TASK_PREFIXES:
        if up.startswith(prefix):
            return task
    return "other"


def _label_from_parts(parts: list[str]) -> int | None:
    for p in parts:
        low = p.lower()
        if "parkinson" in low:
            return 1
        if "healthy" in low or "control" in low:
            return 0
    return None


def scan_italian_pvs(root: str, include_young_controls: bool = False) -> pd.DataFrame:
    """Walk the dataset folder and build a manifest DataFrame.

    Young healthy controls are excluded by default: they are ~25 years old while
    PD patients are ~67, so including them lets a model learn *age* instead of
    Parkinson's -- a classic confound worth mentioning in an interview.
    """
    rows = []
    root_p = Path(root)
    for f in root_p.rglob("*"):
        if f.suffix.lower() not in AUDIO_EXT:
            continue
        rel_parts = list(f.relative_to(root_p).parts)
        label = _label_from_parts(rel_parts[:-1])
        if label is None:
            continue
        if not include_young_controls and any("young" in p.lower() for p in rel_parts):
            continue
        speaker = f.parent.name
        rows.append({"path": str(f), "speaker": speaker, "label": label,
                     "task": _task_from_name(f.stem)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No labelled audio found under {root}. "
                                "Check the folder names or use a CSV manifest.")
    return df.sort_values(["label", "speaker", "path"]).reset_index(drop=True)


def load_manifest(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {"path", "speaker", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    if "task" not in df.columns:
        df["task"] = df["path"].map(lambda p: _task_from_name(Path(p).stem))
    return df


UCI_FEATURES = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "PPE",
]


def load_uci_telemonitoring(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [re.sub(r"\s+", "", c) for c in df.columns]
    needed = {"subject#", "motor_UPDRS", "total_UPDRS", "test_time"} | set(UCI_FEATURES)
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected file format, missing: {sorted(missing)}")
    return df
