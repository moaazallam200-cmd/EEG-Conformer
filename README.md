# EEG Conformer Gen 2 — Optimization, Calibration & Edge Deployment

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1K48x1gIid8vV8_8-YV8pREkLcRWUCGUk?ouid=103164083284769835360)

![Project Title Card](screenshots/01_title_card.png)

## Overview
This repository implements the complete post-architecture **optimization, calibration, robustness testing, and edge deployment benchmarking** stage for a custom EEG Conformer (Gen 2) evaluated across **BCI Competition IV Dataset 2a** (9 subjects × 5 seeds = 45 runs) and **BCI Competition IV Dataset 1** (4 real subjects × 5 seeds = 20 runs).

## Pipeline Stages
1. **Stage 1 — Environment Setup & Drive Mount:** Configures reproducibility seeds, GPU/CPU checks, and checkpoint paths.
2. **Stage 2 — Temperature Calibration & Causal EMA Smoothing:** Lowers probability miscalibration (ECE, Brier, NLL) on 2a and stabilizes continuous predictions on DS1 using leak-free causal exponential moving averages.
3. **Stage 3 — Hyperparameter Sensitivity & Euclidean Alignment:** Systematically tests dropout, learning rate, segmentation-and-reconstruction (SR), and **Euclidean Alignment (`S7_EA`)** across 3 matched seeds.
4. **Stage 4 — Final Multi-Seed Retraining & Edge Benchmark:** Retrains the winning `Gen2_Opt` configuration across all seeds and measures CPU model size and inference latency across **FP32, dynamic INT8, and TorchScript** formats.
5. **Stage 5 — Robustness & Cross-Subject Generalization:** Evaluates degradation under additive Gaussian noise (`SNR 20→0 dB`), random channel dropout (`1→6 channels`), and **Leave-One-Subject-Out (LOSO)** zero-shot vs. few-shot fine-tuning.

## Key Verified Results

| Experiment | Metric | Result |
| --- | --- | --- |
| Calibration (2a, 45 runs) | ECE / Brier / NLL | `0.0926→0.0890` / `0.4559→0.4547` / `0.8407→0.8378` |
| Causal EMA Smoothing (DS1, 20 runs) | Cal-MSE | `0.4887` (Safe) → **`0.4692`** (EMA α=0.1) |
| Euclidean Alignment (`S7_EA`, 2a) | Test Accuracy / Kappa | `67.40%` → **`75.86%`** (`κ = 0.6782`) |
| Final `Gen2_Opt` (2a, 45/45 runs) | Test Accuracy / NLL | **`75.65% ± 0.81%`** / `κ = 0.6753` / `NLL = 0.6464` |
| Edge Benchmark (2a, CPU) | FP32 / INT8 / TorchScript | `148.5 KB (2.67 ms)` / **`129.2 KB (3.31 ms)`** / `190.9 KB (**2.36 ms**)` |
| LOSO Cross-Subject (9 subj × 3 seeds) | Zero-Shot → 20% Few-Shot | `52.28%` → `57.76%` (10%) → **`62.01%`** (20%) |

![Optimization & Robustness Results](screenshots/02_results_visual.png)

## Repository Structure
```
01-eeg-conformer-optimization/
├── eeg_conformer_gen2_optimization.ipynb   # Cleaned, documented Colab notebook
├── README.md
├── requirements.txt
├── FREELANCE_DESCRIPTION.md
└── screenshots/
    ├── 01_title_card.png
    └── 02_results_visual.png
```
