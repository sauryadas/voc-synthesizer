import csv
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Feedback:
    text: str
    source: str = "unknown"
    severity: str = ""
    customer_id: str = ""
    date: str = ""
    extra: dict = field(default_factory=dict)


def load_feedback(path: Path) -> list[Feedback]:
    """
    Load feedback from a CSV file. Required column: 'text'.
    Optional columns: 'source', 'severity', 'customer_id', 'date'.
    Any additional columns are preserved on the Feedback.extra dict.
    """
    known = {"text", "source", "severity", "customer_id", "date"}
    items: list[Feedback] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError(f"CSV must have a 'text' column. Found: {reader.fieldnames}")
        for row in reader:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            items.append(
                Feedback(
                    text=text,
                    source=row.get("source", "unknown") or "unknown",
                    severity=row.get("severity", "") or "",
                    customer_id=row.get("customer_id", "") or "",
                    date=row.get("date", "") or "",
                    extra={k: v for k, v in row.items() if k not in known},
                )
            )
    return items


def write_report(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
