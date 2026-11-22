"""
Step 1 - turn every recording into an interpretable feature vector.

  python scripts/01_extract_features.py --data-root "data/Italian Parkinson's Voice and speech"
  python scripts/01_extract_features.py --manifest my_manifest.csv --praat
  python scripts/01_extract_features.py --demo          # synthetic smoke test
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from os import cpu_count
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import load_manifest, scan_italian_pvs
from src.features import extract_features, load_audio, praat_voice_features
from src.synthetic import make_synthetic_pvs

warnings.filterwarnings("ignore")


def _process_recording(item):
    path, speaker, label, task, use_praat = item
    try:
        y, sr = load_audio(path)
        feats = extract_features(y, sr)
        if use_praat:
            feats.update(praat_voice_features(path))
        return {"path": path, "speaker": speaker, "label": label, "task": task, **feats}
    except Exception as e:
        print(f"  ! skipped {path}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--manifest")
    ap.add_argument("--demo", action="store_true", help="generate + use synthetic data")
    ap.add_argument("--tasks", default="", help="comma list, e.g. vowel_a,reading (default: all)")
    ap.add_argument("--include-young", action="store_true", help="keep young controls (age confound!)")
    ap.add_argument("--praat", action="store_true", help="also add Praat jitter/shimmer/HNR")
    ap.add_argument("--n-jobs", type=int, default=-1, help="number of parallel processes (-1 for all)")
    ap.add_argument("--out", default="data/features.csv")
    a = ap.parse_args()

    if a.demo:
        a.data_root = make_synthetic_pvs("data/synthetic_pvs")
        print(f"[demo] synthetic dataset written to {a.data_root}")
    if a.manifest:
        man = load_manifest(a.manifest)
    elif a.data_root:
        man = scan_italian_pvs(a.data_root, include_young_controls=a.include_young)
    else:
        ap.error("give --data-root, --manifest or --demo")
    if a.tasks:
        man = man[man["task"].isin(a.tasks.split(","))]

    print(f"{len(man)} recordings | {man['speaker'].nunique()} speakers | "
          f"PD speakers: {man[man.label == 1].speaker.nunique()}  "
          f"HC speakers: {man[man.label == 0].speaker.nunique()}")
    print(man["task"].value_counts().to_string())

    items = [(r.path, r.speaker, r.label, r.task, a.praat) for r in man.itertuples(index=False)]
    max_workers = cpu_count() if a.n_jobs == -1 else max(1, a.n_jobs)
    print(f"Extracting features using {max_workers} parallel workers...")

    t0 = time.time()
    rows = []
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for i, res in enumerate(executor.map(_process_recording, items, chunksize=4)):
                if res is not None:
                    rows.append(res)
                if (i + 1) % 50 == 0 or (i + 1) == len(items):
                    print(f"  {i + 1}/{len(items)} processed ({time.time() - t0:.1f}s)")
    else:
        for i, item in enumerate(items):
            res = _process_recording(item)
            if res is not None:
                rows.append(res)
            if (i + 1) % 50 == 0 or (i + 1) == len(items):
                print(f"  {i + 1}/{len(items)} processed ({time.time() - t0:.1f}s)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Successfully extracted features from {len(rows)} recordings in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
