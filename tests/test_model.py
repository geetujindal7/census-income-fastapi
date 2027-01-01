"""Unit tests for training, metrics, inference, preprocessing and slices."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from starter.examples import HIGH_INCOME_EXAMPLE, LOW_INCOME_EXAMPLE
from starter.ml.data import CAT_FEATURES, FEATURE_COLUMNS, LABEL, process_data
from starter.ml.model import (
    compute_model_metrics, compute_slice_metrics, inference,
    load_artifacts, save_artifacts, train_model,
)


@pytest.fixture
def sample_data():
    low = {**LOW_INCOME_EXAMPLE, LABEL: "<=50K"}
    high = {**HIGH_INCOME_EXAMPLE, LABEL: ">50K"}
    return pd.DataFrame([low] * 8 + [high] * 8,
                        columns=FEATURE_COLUMNS + [LABEL])


@pytest.fixture
def trained(sample_data):
    x, y, encoder, lb = process_data(sample_data, CAT_FEATURES, LABEL)
    return x, y, train_model(x, y), encoder, lb


def test_train_model(trained):
    x, _, model, _, _ = trained
    assert isinstance(model, RandomForestClassifier)
    assert model.n_features_in_ == x.shape[1]
    assert set(model.classes_) == {0, 1}


def test_compute_model_metrics():
    precision, recall, f1 = compute_model_metrics(
        np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]),
    )
    assert all(isinstance(metric, float)
               for metric in (precision, recall, f1))
    assert (precision, recall, f1) == pytest.approx((0.5, 0.5, 0.5))
    assert compute_model_metrics(np.array([0]), np.array([0])) == (0, 0, 0)


def test_inference(trained):
    x, y, model, _, _ = trained
    predictions = inference(model, x)
    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == y.shape
    assert np.array_equal(predictions, y)


def test_preprocessing_reuses_encoder_for_unseen_category(trained):
    x, _, _, encoder, lb = trained
    person = {**LOW_INCOME_EXAMPLE, "workclass": "Unseen-workclass"}
    frame = pd.DataFrame([person], columns=FEATURE_COLUMNS)
    result, y, same_encoder, same_lb = process_data(
        frame, CAT_FEATURES, training=False, encoder=encoder, lb=lb,
    )
    assert result.shape == (1, x.shape[1])
    assert len(y) == 0
    assert same_encoder is encoder
    assert same_lb is lb


def test_artifact_round_trip(trained, tmp_path):
    x, _, model, encoder, lb = trained
    save_artifacts(model, encoder, lb, tmp_path)
    loaded_model, loaded_encoder, loaded_lb = load_artifacts(tmp_path)
    assert np.array_equal(inference(model, x), inference(loaded_model, x))
    assert np.array_equal(encoder.categories_[0],
                          loaded_encoder.categories_[0])
    assert np.array_equal(lb.classes_, loaded_lb.classes_)


def test_slice_metrics_covers_every_education_value(trained, sample_data):
    _, _, model, encoder, lb = trained
    results = compute_slice_metrics(
        sample_data, "education", model, encoder, lb,
    )
    assert {row["value"] for row in results} == set(sample_data["education"])
    assert sum(row["support"] for row in results) == len(sample_data)
    for row in results:
        assert all(0.0 <= row[m] <= 1.0
                   for m in ("precision", "recall", "f1"))


def test_final_artifacts_are_loadable():
    model, encoder, lb = load_artifacts()
    assert isinstance(model, RandomForestClassifier)
    assert len(encoder.categories_) == len(CAT_FEATURES)
    assert lb.classes_.tolist() == ["<=50K", ">50K"]
