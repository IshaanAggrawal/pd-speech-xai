# 🎙️ PD-Speech-XAI: Explainable Acoustic Biomarkers & Deep Learning for Parkinson's Disease Detection & Severity Tracking

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%20%26%20Grad--CAM-brightgreen)](https://github.com/shap/shap)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end clinical machine learning framework that detects **Parkinson's Disease (PD)** from voice recordings and tracks **motor UPDRS severity**, paired with dual-spectrum Explainable AI (**SHAP** and **Grad-CAM**).

All core acoustic feature extractors (fundamental frequency, cycle-to-cycle perturbation, spectral envelope, noise ratios) are **implemented from scratch using NumPy and SciPy** and validated against clinical standards (Praat). The entire evaluation protocol enforces strict **speaker-independent cross-validation**, preventing data leakage and inflated accuracy common in naive benchmarks.

---

## 📑 Table of Contents
1. [Clinical Background & Speech Pathology](#1-clinical-background--speech-pathology)
2. [Key Contributions & Methodological Rigor](#2-key-contributions--methodological-rigor)
3. [Architecture & Pipeline](#3-architecture--pipeline)
4. [Empirical Results & Visual Benchmarks](#4-empirical-results--visual-benchmarks)
   - [A. Parkinson's Detection Benchmark](#a-parkinsons-detection-benchmark-italian-pvs)
   - [B. Explainable Biomarkers (SHAP Analysis)](#b-explainable-biomarkers-shap-analysis)
   - [C. Longitudinal UPDRS Severity Tracking](#c-longitudinal-updrs-severity-tracking-uci-telemonitoring)
   - [D. Deep Learning & Grad-CAM Spectrogram Heatmaps](#d-deep-learning--grad-cam-spectrogram-heatmaps)
5. [Repository Structure](#5-repository-structure)
6. [Quick Start & Reproducibility](#6-quick-start--reproducibility)
7. [Unit Testing & Validation](#7-unit-testing--validation)

---

## 1. Clinical Background & Speech Pathology

Over 90% of individuals diagnosed with Parkinson's disease develop **hypokinetic dysarthria**, an extrapyramidal speech disorder caused by basal ganglia dysfunction, rigidity of the laryngeal musculature, and reduced vocal fold excursion. Voice alterations frequently manifest years before prominent motor deficits appear.

This project implements mathematical feature extractors directly mapped to clinical symptoms:

| Clinical Symptom | Perceptual Manifestation | Mathematical Feature Representation |
|---|---|---|
| **Monopitch** | Flat, robotic intonation contour | `f0_std_st`, `f0_range_st` (semitone pitch variability) |
| **Monoloudness** | Inability to vary vocal intensity | `intensity_std_db` (envelope standard deviation in dB) |
| **Phonatory Instability** | Shaky, tremor-affected voicing | Cycle-to-cycle perturbation: `jitter_local`, `jitter_rap`, `shimmer_local`, `shimmer_apq` |
| **Dysphonia / Breathiness** | Incomplete glottal closure, turbulence | `hnr_db` (harmonics-to-noise ratio via autocorrelation), `nhr` |
| **Impaired Articulation** | Incomplete lingual-palatal contact | MFCC cepstral means, standard deviations, and delta velocities |
| **Paucity / Hesitation** | Micro-pauses and speech initiation delay | `voiced_fraction` |

---

## 2. Key Contributions & Methodological Rigor

1. **Zero Speaker Leakage (Stratified Group K-Fold)**:
   - *The Problem*: A patient often contributes multiple recordings (vowels, reading passages, syllables). A naive random split places recordings from the same voice into both training and test partitions, causing models to memorize speaker identity (yielding artificial 98–100% accuracy).
   - *Our Solution*: All cross-validation splits partition by **subject ID**. No individual ever appears in both training and test sets.
2. **Dual-Level Metric Reporting**:
   - Performance is measured at both the **recording level** and the **speaker level** (aggregating per-speaker probabilities via soft voting). The speaker-level metric directly mirrors the clinician's diagnostic workflow (one diagnosis per patient).
3. **Age Confounder Mitigation**:
   - The Italian PVS cohort contains elderly PD patients (~67 years old) and a subset of young healthy controls (~25 years old). Including young controls enables models to learn normal biological aging instead of Parkinson's pathology. Young controls are filtered out by default to ensure fair, disease-specific learning.
4. **Transparent, From-Scratch Feature Engineering**:
   - Pitch tracking uses normalized autocorrelation with Boersma window correction and an octave-jump guard (picking the first significant peak $\ge 85\%$ of the maximum).
   - Jitter and shimmer compute cycle boundaries with sub-sample parabolic interpolation and a 1.3 period factor to discard unvoiced segments.
5. **Multi-Modal Explainable AI (XAI)**:
   - **Feature-Level**: TreeExplainer exact Shapley values (`SHAP`) highlight which physical vocal biomarkers drove decisions globally and for individual patients.
   - **Signal-Level**: Grad-CAM visual heatmaps identify which time-frequency bands in log-mel spectrograms prompted deep neural network activations.

---

## 3. Architecture & Pipeline

```mermaid
flowchart TD
    subgraph Input ["1. Input Modalities"]
        A1["Acoustic Audio (.wav)<br/>Italian PVS Dataset"]
        A2["Clinical Voice Telemonitoring<br/>UCI Dataset (5,875 records)"]
    end

    subgraph Preprocessing ["2. Preprocessing & Extraction"]
        B1["Silence Trimming & Normalization<br/>Resample 16 kHz mono"]
        B2["From-Scratch Feature Engine<br/>F0, Jitter, Shimmer, HNR, MFCCs"]
        B3["Log-Mel Spectrogram Extraction<br/>CMVN & SpecAugment"]
    end

    subgraph Modeling ["3. Evaluation & Modeling (Strict Subject-Wise Split)"]
        C1["Stratified Group K-Fold<br/>(Zero Speaker Leakage)"]
        C2["Ensemble Classifiers<br/>RF, XGBoost, HistGB, LogReg"]
        C3["Spectrogram CNN<br/>4-Layer ConvNet + BatchNorm"]
        C4["UPDRS Severity Regression<br/>Patient-Wise & Temporal Split"]
    end

    subgraph XAI ["4. Clinical Explainability (XAI)"]
        D1["Global & Per-Speaker SHAP<br/>Biomarker contribution attribution"]
        D2["Grad-CAM Saliency Maps<br/>Time-frequency dysarthria hotspots"]
        D3["Longitudinal Patient Tracking<br/>Progression curves over time"]
    end

    A1 --> B1
    B1 --> B2 & B3
    B2 --> C1 --> C2
    B3 --> C1 --> C3
    A2 --> C4
    C2 --> D1
    C3 --> D2
    C4 --> D3
```

---

## 4. Empirical Results & Visual Benchmarks

### A. Parkinson's Detection Benchmark (Italian PVS)
Evaluated across **786 recordings** from **46 elderly participants** (24 PD patients, 22 Elderly Healthy Controls) under **5-Fold Stratified Group K-Fold CV**:

| Metric | Random Forest (RF) | XGBoost (XGB) | HistGradientBoosting | Logistic Regression |
|---|:---:|:---:|:---:|:---:|
| **Speaker AUC** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.987 ± 0.030 |
| **Speaker Accuracy** | 95.5% ± 6.2% | **97.5% ± 5.6%** | **97.5% ± 5.6%** | 95.3% ± 6.5% |
| **Speaker Balanced Acc** | 95.2% ± 7.3% | **96.7% ± 7.5%** | **96.7% ± 7.5%** | 94.2% ± 8.1% |
| **Speaker Sensitivity (Recall)** | 93.3% ± 14.9% | 93.3% ± 14.9% | 93.3% ± 14.9% | 93.3% ± 14.9% |
| **Speaker Specificity** | 97.1% ± 6.4% | **100.0% ± 0.0%** | **100.0% ± 0.0%** | 95.0% ± 11.2% |
| **Speaker F1-Score** | 0.931 ± 0.096 | **0.960 ± 0.089** | **0.960 ± 0.089** | 0.942 ± 0.089 |
| **Recording AUC** | **0.982 ± 0.015** | 0.972 ± 0.045 | 0.971 ± 0.042 | 0.953 ± 0.087 |
| **Recording Accuracy** | 92.8% ± 2.7% | 93.5% ± 4.0% | 93.0% ± 2.6% | **93.8% ± 4.3%** |

#### ROC Curves & Performance Diagnostics
<p align="center">
  <img src="results/detection/roc_curves_comparison.png" width="85%" alt="ROC Curves Comparison"/>
</p>

#### Confusion Matrix & Multi-Model Comparison
<p align="center">
  <img src="results/detection/confusion_matrix_rf.png" width="48%" alt="Confusion Matrix"/>
  <img src="results/detection/model_comparison_bar.png" width="48%" alt="Model Comparison Bar Chart"/>
</p>

---

### B. Explainable Biomarkers (SHAP Analysis)

To ensure clinical trust, model predictions are interpreted using game-theoretic Shapley values. 

<p align="center">
  <img src="results/detection/explain/shap_beeswarm.png" width="55%" alt="SHAP Beeswarm Plot"/>
  <img src="results/detection/explain/feature_importance.png" width="42%" alt="Feature Importance"/>
</p>

**Key Clinical Insights from SHAP**:
1. **Intensity Variation (`intensity_std_db`)**: The single strongest predictor of PD. Patients exhibit markedly compressed loudness dynamics (monoloudness) compared to healthy controls.
2. **Harmonics-to-Noise Ratio (`hnr_db`)**: Reduced HNR directly correlates with perceived breathiness and hoarseness, reflecting incomplete vocal fold closure and turbulent glottal airflow.
3. **Cepstral Envelope Disruption (`mfcc0_std`, `mfcc5_mean`, `mfcc1_std`)**: Significant degradation in higher spectral order dynamics, capturing imprecise articulation and vowel formant blurring.

---

### C. Longitudinal UPDRS Severity Tracking (UCI Telemonitoring)

Evaluated on **5,875 recordings** from **42 early-stage PD patients** over a 6-month period predicting motor UPDRS score (mean: 21.3, SD: 8.1):

| Protocol | Objective | Model MAE | Baseline MAE | $R^2$ Score |
|---|---|:---:|:---:|:---:|
| **Subject Split (GroupKFold)** | Predict severity for a *new, unseen* patient | 7.42 ± 0.34 | 7.10 ± 0.70 | -0.25 |
| **Temporal Split (70/30)** | *Track disease progression* for an existing patient | **5.79** | 6.89 | **+0.25** |

<p align="center">
  <img src="results/severity/pred_vs_true_comparison.png" width="85%" alt="Predicted vs True UPDRS"/>
</p>

<p align="center">
  <img src="results/severity/longitudinal_tracking_samples.png" width="95%" alt="Longitudinal Patient Tracking Timeline"/>
</p>

> **Key Finding**: Voice features vary substantially across individuals. Predicting UPDRS across unknown individuals from acoustic features alone is inherently challenging. However, in **longitudinal telemonitoring** (tracking the same patient over subsequent clinic visits), the model significantly outperforms the baseline ($MAE = 5.79$ vs $6.89$), making it a viable remote monitoring instrument.

---

### D. Deep Learning & Grad-CAM Spectrogram Heatmaps

A 4-layer convolutional neural network (SpecCNN) was trained directly on log-mel spectrograms (80 mel bands, 10 ms hop size, per-utterance CMVN) to learn representations without explicit feature engineering.

<p align="center">
  <img src="results/cnn/gradcam_band_profile.png" width="48%" alt="Grad-CAM Frequency Profile"/>
  <img src="results/cnn/gradcam_PD_0.png" width="48%" alt="Grad-CAM PD Spectrogram"/>
</p>

* **Frequency Sensitivity Profile**: Grad-CAM saliency highlights that the CNN primarily focuses on the **100 Hz – 1,000 Hz** range (fundamental frequency and first formants $F_1$), as well as high-frequency harmonic decay ($> 3,000$ Hz) where turbulent breath noise dominates.

---

## 5. Repository Structure

```
pd-speech-xai/
├── src/
│   ├── features.py          # From-scratch feature extraction: F0, Jitter, Shimmer, HNR, MFCCs
│   ├── data.py              # Robust loaders for Italian PVS & UCI Telemonitoring datasets
│   ├── evaluate.py          # Stratified Group K-Fold CV, recording- & speaker-level metrics
│   ├── explain.py           # SHAP TreeExplainer, Beeswarm plots, per-speaker attributions
│   ├── cnn.py               # Spectrogram dataset, SpecCNN architecture, Grad-CAM module
│   └── synthetic.py         # Synthetic voice generator for smoke testing and CI
├── scripts/
│   ├── 01_extract_features.py   # Multi-core audio-to-biomarker feature pipeline
│   ├── 02_train_detection.py    # Cross-validated PD classification + SHAP explanations
│   ├── 03_train_severity.py     # UPDRS severity regression (Subject & Temporal split)
│   └── 04_train_cnn_gradcam.py  # Spectrogram CNN training and Grad-CAM generation
├── tests/
│   └── test_features.py     # Mathematical verification of pitch/jitter algorithms
├── results/
│   ├── detection/           # Classification metrics, ROC curves, confusion matrices, SHAP
│   ├── severity/            # UPDRS predictions, longitudinal timelines, error distributions
│   └── cnn/                 # Grad-CAM overlays, mel band profiles, model weights
├── requirements.txt         # Environment dependencies
├── .gitignore               # Clean repository exclusion rules (ignoring raw data & notes)
└── README.md                # Comprehensive project documentation
```

---

## 6. Quick Start & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/your-username/pd-speech-xai.git
cd pd-speech-xai

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Feature Extraction
Extract 50+ acoustic biomarkers from raw audio recordings using multi-core parallel processing:
```bash
python scripts/01_extract_features.py \
  --data-root "data/Italian Parkinson's Voice and speech" \
  --out data/features.csv \
  --n-jobs -1
```

### 3. Train Detection & Generate Explanations
Train multi-model benchmarks (RF, XGBoost, HistGB, LogReg) with strict speaker-wise cross-validation and compute SHAP explanations:
```bash
python scripts/02_train_detection.py \
  --features data/features.csv \
  --compare \
  --out results/detection
```

### 4. Train UPDRS Severity Model
Evaluate cross-subject and longitudinal telemonitoring progression models:
```bash
python scripts/03_train_severity.py \
  --data data/parkinsons_updrs.data \
  --target motor_UPDRS \
  --model xgb \
  --out results/severity
```

### 5. Train Spectrogram CNN & Grad-CAM
Train the convolutional model on log-mel spectrograms and extract time-frequency Grad-CAM heatmaps:
```bash
python scripts/04_train_cnn_gradcam.py \
  --data-root "data/Italian Parkinson's Voice and speech" \
  --task vowel_a \
  --epochs 20 \
  --out results/cnn
```

---

## 7. Unit Testing & Validation

All core mathematical functions are verified against synthetic test signals with ground-truth parameters (ensuring pitch tracking recovers exact fundamental frequencies without octave errors and jitter/shimmer scale correctly with perturbation):

```bash
python tests/test_features.py
```

Expected output:
```text
PASS test_pitch_is_accurate_no_octave_errors
PASS test_jitter_and_shimmer_increase_with_true_perturbation
PASS test_feature_vector_is_complete
```

---

## 📜 Citation & Datasets

- **Italian Parkinson's Voice and Speech**: Dimauro et al., IEEE DataPort (2017).
- **UCI Parkinson's Telemonitoring**: Tsanas et al., IEEE Transactions on Biomedical Engineering (2010).
- **Boersma, P. (1993)**: *Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound*. Proceedings of the Institute of Phonetic Sciences.
- **Lundberg, S. M. & Lee, S.-I. (2017)**: *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- **Selvaraju, R. R. et al. (2017)**: *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV.
