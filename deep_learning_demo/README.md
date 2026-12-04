# Deep Learning Demo — PyTorch MLP

This optional example trains a small multilayer perceptron (MLP) for binary classification on generated numerical data.

> This is a self-contained learning/portfolio demonstration using synthetic data. It is not a production risk model and does not use confidential employer data.

## What it demonstrates

- PyTorch model definition with fully connected layers
- ReLU activations and dropout
- Mini-batch training with DataLoader
- Binary cross-entropy with logits
- Adam optimization
- Holdout accuracy calculation
- Reproducible random seeds

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python train.py
```

The example prints training loss every five epochs and a final holdout accuracy. The result is a demonstration metric on generated data, not a benchmark.

## Files

- `model.py` — MLP architecture
- `train.py` — synthetic data generation and training loop
- `requirements.txt` — optional PyTorch dependency

## Next steps

- Compare against the scikit-learn baseline
- Add validation-based early stopping
- Track precision, recall, F1 and ROC-AUC
- Add model checkpointing and experiment tracking
