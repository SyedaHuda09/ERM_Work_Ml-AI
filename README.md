# ERM Risk Classification — Machine Learning Portfolio Project

A reproducible machine-learning demonstration exploring how structured operational indicators can support risk classification and decision support.

> **Portfolio implementation:** The runnable baseline in this repository uses generated synthetic data. It is an independently developed demonstration, not confidential employer code, a production risk model, or a claim that the original historical work used this exact implementation.

## Problem framing

Operational risk teams may need to prioritize observations using indicators such as incident frequency, severity, exposure, control gaps, and near-miss counts. This project demonstrates a simple supervised-learning workflow for classifying fictional observations into lower- and higher-risk groups.

## Current implementation

- Deterministic synthetic dataset generation with NumPy
- Five numeric input features
- Random Forest binary classifier in a scikit-learn pipeline
- Stratified train/test split
- Accuracy, precision, recall, F1, and ROC-AUC evaluation
- Automated tests for reproducibility, output shape, and model evaluation

## Features

| Feature | Meaning in this synthetic demo |
|---|---|
| incident_frequency | Fictional count of reported incidents |
| severity_score | Fictional severity indicator from 1–10 |
| exposure_hours | Fictional exposure-hours estimate |
| control_gap_score | Fictional control-gap indicator from 0–10 |
| near_miss_count | Fictional near-miss count |

The target label is generated from a transparent synthetic risk signal with added noise. It is intended for demonstrating a workflow, not for estimating real-world risk.

## Run locally

```bash
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python generate_demo.py
pytest -q
```

The demo prints holdout metrics as JSON. Results are deterministic for the default random seed and dependency behavior, but they are not evidence of performance on real operational data.

## Project structure

```text
ERM_Work_Ml-AI/
├── assess_category.py       # Existing assessment categorization API prototype
├── ml_pipeline.py           # Synthetic-data ML training and evaluation
├── generate_demo.py         # Reproducible demo runner
├── requirements.txt
├── tests/
│   └── test_ml_pipeline.py
└── README.md
```

## Optional deep-learning example\n\nThe `deep_learning_demo/` folder contains a separate PyTorch MLP training example on generated data. Install its optional dependency from that folder and follow its README. It is intentionally separate from the scikit-learn baseline.\n\n## Next steps

- Add cross-validation and calibration analysis
- Compare Logistic Regression and tree-based baselines
- Add model explainability and feature-importance review
- Add data validation and drift checks
- Add a documented API boundary and model-card-style limitations
- Replace synthetic data only with data that is explicitly approved for public use

## Responsible use

Do not use this demonstration to make safety, employment, financial, or regulatory decisions. Real deployments require representative approved data, domain review, bias assessment, monitoring, and human oversight.

## Skills demonstrated

**Machine Learning · Supervised Classification · Python · NumPy · scikit-learn · Model Evaluation · Testing · Risk Analytics**
