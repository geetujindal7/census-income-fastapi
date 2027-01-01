"""Train on the original Census dataset and report holdout/slice metrics."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from starter.ml.data import CAT_FEATURES, FEATURE_COLUMNS, LABEL, process_data
from starter.ml.model import (
    compute_model_metrics, compute_slice_metrics, inference,
    save_artifacts, train_model,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Train, evaluate, persist artifacts, and write reproducible reports."""
    data = pd.read_csv(ROOT / "data" / "census.csv", skipinitialspace=True)
    data.columns = data.columns.str.strip()
    for column in data.select_dtypes(include="object"):
        data[column] = data[column].str.strip()
    data = data[FEATURE_COLUMNS + [LABEL]]
    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data[LABEL],
    )
    x_train, y_train, encoder, lb = process_data(
        train, CAT_FEATURES, LABEL,
    )
    x_test, y_test, _, _ = process_data(
        test, CAT_FEATURES, LABEL, training=False, encoder=encoder, lb=lb,
    )
    model = train_model(x_train, y_train)
    predictions = inference(model, x_test)
    precision, recall, f1 = compute_model_metrics(y_test, predictions)
    metrics = {
        "dataset_rows": len(data),
        "train_rows": len(train),
        "test_rows": len(test),
        "test_positive": int(y_test.sum()),
        "test_negative": int(len(y_test) - y_test.sum()),
        "predicted_positive": int(predictions.sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "random_state": 42,
    }
    save_artifacts(model, encoder, lb)
    (ROOT / "model" / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    lines = [
        "Census income classifier — held-out categorical slice performance",
        "Positive class: >50K; undefined metrics are reported as 0.",
        "Small or zero-positive slices require cautious interpretation.",
    ]
    for feature in ["education"] + [
        name for name in CAT_FEATURES if name != "education"
    ]:
        lines.append(f"\nFeature: {feature}")
        for row in compute_slice_metrics(test, feature, model, encoder, lb):
            lines.append(
                f"{row['value']}: n={row['support']}, "
                f"actual_positive={row['actual_positive']}, "
                f"predicted_positive={row['predicted_positive']}, "
                f"precision={row['precision']:.4f}, "
                f"recall={row['recall']:.4f}, f1={row['f1']:.4f}"
            )
    output = "\n".join(lines) + "\n"
    (ROOT / "slice_output.txt").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
