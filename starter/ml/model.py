"""Training, evaluation, persistence, and inference for the classifier."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.ml.data import CAT_FEATURES, FEATURE_COLUMNS, LABEL, process_data

MODEL_DIR = Path(__file__).resolve().parents[2] / "model"


def train_model(X_train: np.ndarray,
                y_train: np.ndarray) -> RandomForestClassifier:
    """Fit a reproducible random forest classifier."""
    model = RandomForestClassifier(
        n_estimators=160, max_depth=16, min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    )
    return model.fit(X_train, y_train)


def compute_model_metrics(
    y: np.ndarray, preds: np.ndarray,
) -> tuple[float, float, float]:
    """Return positive-class precision, recall, and F1; zero if undefined."""
    return (
        float(precision_score(y, preds, zero_division=0)),
        float(recall_score(y, preds, zero_division=0)),
        float(f1_score(y, preds, zero_division=0)),
    )


def inference(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Return a binary prediction for each row."""
    return model.predict(X)


def save_artifacts(
    model: RandomForestClassifier, encoder: OneHotEncoder,
    lb: LabelBinarizer, directory: Path = MODEL_DIR,
) -> None:
    """Persist the model and all fitted preprocessing artifacts."""
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "model.joblib", compress=3)
    joblib.dump(encoder, directory / "encoder.joblib", compress=3)
    joblib.dump(lb, directory / "label_binarizer.joblib", compress=3)


def load_artifacts(
    directory: Path = MODEL_DIR,
) -> tuple[RandomForestClassifier, OneHotEncoder, LabelBinarizer]:
    """Load trusted, locally saved artifacts without refitting."""
    return (
        joblib.load(directory / "model.joblib"),
        joblib.load(directory / "encoder.joblib"),
        joblib.load(directory / "label_binarizer.joblib"),
    )


def compute_slice_metrics(
    data: pd.DataFrame, feature: str, model: RandomForestClassifier,
    encoder: OneHotEncoder, lb: LabelBinarizer,
) -> list[dict]:
    """Evaluate each distinct value of a categorical feature on held-out data."""
    if feature not in CAT_FEATURES:
        raise ValueError("Select a categorical feature.")
    results = []
    for value, subset in data.groupby(feature, sort=True, dropna=False):
        x, y, _, _ = process_data(
            subset[FEATURE_COLUMNS + [LABEL]], CAT_FEATURES, LABEL,
            training=False, encoder=encoder, lb=lb,
        )
        predictions = inference(model, x)
        precision, recall, f1 = compute_model_metrics(y, predictions)
        results.append({
            "feature": feature, "value": str(value), "support": len(subset),
            "actual_positive": int(y.sum()),
            "predicted_positive": int(predictions.sum()),
            "precision": precision, "recall": recall, "f1": f1,
        })
    return results
