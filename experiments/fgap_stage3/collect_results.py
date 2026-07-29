import csv
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence


NA = "NA"


def read_csv_rows(path: str, missing: List[str]) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        missing.append(path)
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: str, missing: List[str]) -> Dict[str, object]:
    if not os.path.exists(path):
        missing.append(path)
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: object, default: float = 0.0) -> float:
    try:
        if value in {None, "", NA}:
            return default
        return float(value)
    except Exception:
        return default


def mean(values: Iterable[object], default: object = NA) -> object:
    vals = [as_float(v) for v in values if v not in {None, "", NA}]
    return sum(vals) / len(vals) if vals else default


def sum_values(values: Iterable[object], default: object = NA) -> object:
    vals = [as_float(v) for v in values if v not in {None, "", NA}]
    return sum(vals) if vals else default


def find_row(rows: Sequence[Dict[str, str]], **criteria: str) -> Optional[Dict[str, str]]:
    for row in rows:
        if all(str(row.get(key, "")) == str(value) for key, value in criteria.items()):
            return row
    return None


def filter_rows(rows: Sequence[Dict[str, str]], **criteria: str) -> List[Dict[str, str]]:
    out = []
    for row in rows:
        if all(str(row.get(key, "")) == str(value) for key, value in criteria.items()):
            out.append(row)
    return out


def group_mean(rows: Sequence[Dict[str, str]], field: str) -> object:
    return mean([row.get(field, NA) for row in rows])


def bool_rate(rows: Sequence[Dict[str, str]], field: str) -> object:
    vals = []
    for row in rows:
        value = str(row.get(field, "")).lower()
        if value in {"true", "1", "1.0"}:
            vals.append(1.0)
        elif value in {"false", "0", "0.0"}:
            vals.append(0.0)
    return sum(vals) / len(vals) if vals else NA


def fmt(value: object, digits: int = 4) -> object:
    if value == NA:
        return NA
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return value
