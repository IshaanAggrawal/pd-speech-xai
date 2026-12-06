# PD-Speech-XAI: detecting Parkinson's disease from voice, with explanations

A small research project. It checks whether voice recordings carry patterns that separate people with
Parkinson's disease (PD) from healthy people of the same age, whether voice can estimate motor severity
(UPDRS), and which voice features the models rely on.

It is an experiment on public data, **not a medical tool**.

**Quick start:** open `notebooks/01_speech_walkthrough.ipynb` and run all cells. It runs the whole project
on the real data and explains every step.

---

## 1. Why voice?

Parkinson's often causes *hypokinetic dysarthria*: speech becomes quieter, flatter and less clear. Each
sign can be measured:

| What a clinician hears | What I measure | Feature names |
|---|---|---|
| Flat pitch (monopitch) | How much the pitch moves, in semitones | `f0_std_st`, `f0_range_st` |
| Flat loudness (monoloudness) | How much the loudness moves, in dB | `intensity_std_db` |
| Shaky voice | Cycle-to-cycle changes in period and amplitude | `jitter_*`, `shimmer_*` |
| Breathy or hoarse voice | Periodic sound vs noise | `hnr_db` |
| Unclear articulation | Shape of the spectrum | `mfcc*_mean`, `mfcc*_std`, `dmfcc*_std` |
| Pauses | Share of frames with voice | `voiced_fraction` |

All features are written from scratch with NumPy/SciPy (`src/features.py`), so every step can be
explained. Praat (the clinical reference tool) can be used to cross-check them.

## 2. Data

| Dataset | What is in it | Used for |
|---|---|---|
| **Italian Parkinson's Voice and Speech** (Dimauro et al., 2017) | 28 PD sessions, 22 elderly controls, 15 young controls; vowels, syllables, reading, phrases, sentences | PD vs healthy |
| **UCI Parkinson's Telemonitoring** (Tsanas et al., 2010) | 5,875 recordings from 42 early-PD patients over 6 months; 16 voice measures already computed by the authors; motor and total UPDRS | Severity |

After loading: **786 recordings, 46 speakers (24 PD, 22 elderly controls), 54 model features.**

Things I found when checking the data (Part B of the notebook):

- **Some PD people were recorded twice.** The 28 PD sessions come from fewer people. Grouping by person
  keeps both sessions in the same fold.
- **Recording conditions differ.** The 2016 PD sessions (folders `1-5` and `6-10`) were recorded at
  44.1 kHz; every other file, including all controls, is 16 kHz from 2017. Everything is resampled to
  16 kHz, and I re-ran the models on 16 kHz files only (section 4).
- **Young controls are excluded.** They are ~40 years younger than the patients, so a model could learn
  age instead of disease.

## 3. Method

```
audio (.wav) -> mono, 16 kHz, trim silence -> 54 voice features per recording
             -> classifier inside a Pipeline (imputer [+ scaler] + model)
             -> 5-fold cross-validation, every speaker in ONE fold (StratifiedGroupKFold)
             -> speaker score = average of that speaker's recording probabilities
             -> SHAP / permutation importance
```

Main choices and why:

1. **Split by speaker, not by recording.** The 54 features can identify *who* is speaking 77.5% of the
   time (chance: 2.2%). If a person is in both train and test, the model can partly recognise the person.
2. **Preprocessing inside the Pipeline**, so the imputer and scaler only learn from training folds.
3. **Simple models first** (Logistic Regression, Random Forest, HistGradientBoosting, XGBoost), then a
   small CNN on spectrograms. 46 speakers is too few to rely on deep learning.
4. **Report the spread.** Mean ± SD over 5 folds × 3 seeds, at speaker level (one decision per person).
5. **Explanations are clues, not proof.** They show what the model used, not what causes PD.

## 4. Results

All numbers below come from the final run of `notebooks/01_speech_walkthrough.ipynb` on the real data
(6 Dec 2026, Windows, RTX 4050 GPU for the CNN; saved in `results/notebook/summary_for_interview.csv`).

### PD vs healthy elderly (speaker-wise CV, 5 folds × 3 seeds)

| Model | Speaker AUC | Speaker balanced accuracy | Speaker sensitivity | Speaker specificity | Recording AUC |
|---|---|---|---|---|---|
| XGBoost | 1.000 ± 0.000 | 0.977 ± 0.051 | 0.953 ± 0.102 | 1.000 ± 0.000 | 0.977 ± 0.031 |
| HistGradientBoosting | 1.000 ± 0.000 | 0.970 ± 0.054 | 0.953 ± 0.102 | 0.987 ± 0.052 | 0.976 ± 0.029 |
| Logistic Regression | 0.996 ± 0.017 | 0.964 ± 0.057 | 0.953 ± 0.102 | 0.974 ± 0.072 | 0.968 ± 0.057 |
| Random Forest | 1.000 ± 0.000 | 0.959 ± 0.057 | 0.953 ± 0.102 | 0.964 ± 0.078 | 0.979 ± 0.023 |

The models are close to each other, so the signal is in the features, not in the choice of model. With
only ~9 test speakers per fold, one wrong person moves accuracy by about 11 points.

### Checks I ran on that result

| Check | Result | What it means |
|---|---|---|
| Recording-wise split vs speaker-wise split (RF AUC) | 0.994 vs 0.974 | Mixing a person's recordings across train and test inflates the score |
| Speaker identification from the features | 77.5% (chance 2.2%) | The features carry identity, which is why the split matters |
| 16 kHz recordings only (39 speakers) | speaker AUC 1.000, balanced acc. 0.993 | The result does not depend on the 44.1 kHz sessions |
| Per task: vowels only | AUC 0.93 to 0.96 | Sustained vowels carry the least information |
| Per task: reading, phrases, sentences | AUC 0.997 to 1.000 | Connected speech carries the most |
| Importance stability across folds | Spearman 0.76 (0.61 to 0.93) | The feature ranking is fairly stable |
| My jitter / shimmer / HNR vs Praat (30 vowels) | Spearman 0.51 / 0.81 / 0.96 | HNR and shimmer agree with the clinical tool; my jitter is ~3x Praat's and only moderately correlated |

### What the models rely on

Top features by mean |SHAP| (HistGradientBoosting): `intensity_std_db` (2.18), `hnr_db` (1.26),
`mfcc5_mean`, `mfcc9_mean`, `mfcc4_mean`. Per-speaker example: for the most confidently flagged PD speaker,
low loudness variation pushed the score toward PD by +2.30; for the most confident control it pushed
toward healthy by −2.01. Speaker-level tests (Mann-Whitney, Bonferroni-corrected) agree:

| Feature | PD median | Control median | Fits the clinical picture? |
|---|---|---|---|
| `intensity_std_db` (loudness variation) | 4.2 dB | 7.1 dB | Yes: monoloudness |
| `f0_std_st` (pitch variation) | 1.6 st | 3.2 st | Yes: monopitch |
| `hnr_db` (harmonics-to-noise) | 20.6 dB | 15.5 dB | **No**: PD voices are *less* noisy here |

The HNR direction is the opposite of the textbook (breathy PD voice). Possible reasons: recording
conditions, medication state, or the controls' recording setup. It is a reason to test on another
dataset before trusting any single feature.

### Severity: motor UPDRS (UCI telemonitoring, XGBoost)

| Question | MAE | Mean-baseline MAE | R² |
|---|---|---|---|
| New patient (GroupKFold by patient) | 7.42 | 7.10 | −0.25 |
| Later recordings of a known patient (first 70% train, last 30% test) | 5.79 | 6.89 | +0.25 |

For a new patient, voice does **not** beat guessing the average. The temporal result looks better but is
flattering: UPDRS was rated at clinic visits and filled in between them (about 26 distinct values per
patient over ~140 recordings), so nearby recordings share almost the same label.

### Spectrogram CNN + Grad-CAM (trained on GPU)

4-block CNN on 64-band log-mel spectrograms, speaker-wise 5-fold CV, trained on an RTX 4050.

| Input | Speaker AUC | What happened at threshold 0.5 |
|---|---|---|
| Sustained vowel /a/ (99 recordings) | 0.769 ± 0.374 | Predicted almost everyone healthy (sensitivity 0 in 3 of 5 folds) |
| Reading passage (94 recordings) | 0.778 | Predicted everyone PD (specificity 0 in every fold) |

The CNN ranks speakers moderately (AUC ~0.77) but its probabilities are badly calibrated, so its yes/no
decisions collapse to one class. With ~90 recordings it cannot learn from scratch what 54 hand-made
features capture. Grad-CAM images are in `results/cnn/` and `results/cnn_reading/` and are exploratory only.
The fix is a pretrained speech model (wav2vec 2.0 / HuBERT) plus threshold calibration.

## 5. Limitations

- One small dataset (46 speakers), one language, one site. No external test set yet.
- Recording conditions differ between groups; the 16 kHz check helps but cannot rule out every
  difference (room, microphone, medication state).
- Severity for new patients is not better than the mean.
- The CNN is unreliable at this data size.

**Next steps:** test on PC-GITA (Spanish) or MDVR-KCL (English); try wav2vec 2.0 / HuBERT embeddings
from early or middle layers; improve my jitter cycle detection to match Praat more closely; per-task models; calibrate thresholds.

## 6. How to run

```bash
pip install -r requirements.txt jupyter

# everything, explained step by step (recommended)
jupyter notebook notebooks/01_speech_walkthrough.ipynb

# or the scripts one by one
python scripts/01_extract_features.py --data-root "data/Italian Parkinson's Voice and speech" --out data/features.csv
python scripts/02_train_detection.py --features data/features.csv --compare
python scripts/03_train_severity.py --data data/parkinsons_updrs.data --target motor_UPDRS --model xgb
python scripts/04_train_cnn_gradcam.py --data-root "data/Italian Parkinson's Voice and speech" --task vowel_a
python tests/test_features.py
```

## 7. Files

```
notebooks/01_speech_walkthrough.ipynb   whole project on real data, with explanations
src/features.py      audio loading, pitch, jitter, shimmer, HNR, MFCC, log-mel (from scratch)
src/data.py          dataset loaders (Italian PVS, UCI telemonitoring)
src/evaluate.py      models, speaker-wise CV, severity CV, temporal split
src/explain.py       SHAP / permutation importance, per-speaker explanations
src/cnn.py           spectrogram CNN and Grad-CAM
src/synthetic.py     fake voices for tests only
scripts/01-04        command-line versions of each step
tests/               checks that pitch, jitter and shimmer recover known values
results/             saved metrics, plots and the notebook's summary table
```

## 8. References

- Dimauro G. et al. (2017). Italian Parkinson's Voice and Speech. IEEE DataPort.
- Tsanas A., Little M. et al. (2010). Accurate telemonitoring of Parkinson's disease progression by
  noninvasive speech tests. IEEE Trans. Biomed. Eng.
- Boersma P. (1993). Accurate short-term analysis of the fundamental frequency and the
  harmonics-to-noise ratio of a sampled sound.
- Lundberg S. & Lee S.-I. (2017). A unified approach to interpreting model predictions (SHAP). NeurIPS.
- Selvaraju R. et al. (2017). Grad-CAM. ICCV.
