"""Remove surrounding whitespace while preserving original CSV field names."""

import csv
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "census.csv"


def clean_csv(path: Path = DATA_PATH) -> None:
    """Trim CSV fields (including headers); preserve all nonblank records."""
    with path.open(newline="", encoding="utf-8") as source:
        rows = [
            [field.strip() for field in row]
            for row in csv.reader(source) if any(field.strip() for field in row)
        ]
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerows(rows)


if __name__ == "__main__":
    clean_csv()
    print(f"Whitespace removed from {DATA_PATH.name}.")
