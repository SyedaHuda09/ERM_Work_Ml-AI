"""Run the ERM synthetic-data classification demonstration."""
import json

from ml_pipeline import evaluate_model, make_synthetic_dataset


def main() -> None:
    X, y = make_synthetic_dataset()
    _, metrics = evaluate_model(X, y)
    print(json.dumps(metrics.to_dict(), indent=2))


if __name__ == "__main__":
    main()
