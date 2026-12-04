import numpy as np
import pytest

from ml_pipeline import evaluate_model, make_synthetic_dataset


def test_synthetic_dataset_is_reproducible_and_has_expected_shape():
    X1, y1 = make_synthetic_dataset(n_samples=120, random_state=7)
    X2, y2 = make_synthetic_dataset(n_samples=120, random_state=7)

    assert X1.shape == (120, 5)
    assert y1.shape == (120,)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    assert set(np.unique(y1)) == {0, 1}


def test_model_evaluation_returns_valid_metrics():
    X, y = make_synthetic_dataset(n_samples=240)
    model, metrics = evaluate_model(X, y)

    assert metrics.train_rows + metrics.test_rows == 240
    for value in (
        metrics.accuracy,
        metrics.precision,
        metrics.recall,
        metrics.f1,
        metrics.roc_auc,
    ):
        assert 0.0 <= value <= 1.0
    assert len(model.predict(X[:5])) == 5


def test_dataset_rejects_too_few_rows():
    with pytest.raises(ValueError):
        make_synthetic_dataset(n_samples=10)
