"""Feature definitions and fitted preprocessing for Census income inference."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

CAT_FEATURES = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]
FEATURE_COLUMNS = [
    "age", "workclass", "fnlgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
]
LABEL = "salary"


def process_data(
    X: pd.DataFrame,
    categorical_features: list[str] | None = None,
    label: str | None = None,
    training: bool = True,
    encoder: OneHotEncoder | None = None,
    lb: LabelBinarizer | None = None,
) -> tuple[np.ndarray, np.ndarray, OneHotEncoder, LabelBinarizer]:
    """Fit preprocessing on training data or reuse it for evaluation/inference."""
    categorical_features = categorical_features or []
    y = X[label].to_numpy() if label is not None else np.array([])
    features = X.drop(columns=[label]) if label is not None else X
    categorical = features[categorical_features]
    continuous = features.drop(columns=categorical_features).to_numpy()

    if training:
        if label is None:
            raise ValueError("A label is required when fitting preprocessing.")
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        lb = LabelBinarizer()
        encoded = encoder.fit_transform(categorical)
        y = lb.fit_transform(y).ravel()
    else:
        if encoder is None or lb is None:
            raise ValueError("Fitted encoder and label binarizer are required.")
        encoded = encoder.transform(categorical)
        if label is not None:
            y = lb.transform(y).ravel()

    processed = np.concatenate([continuous, encoded], axis=1)
    return processed, y, encoder, lb
