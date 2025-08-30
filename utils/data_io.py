import json
import os
import random
from typing import List, Dict, Any, Tuple, Optional

from sklearn.model_selection import train_test_split


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _get_text(entry: Dict[str, Any]) -> str:
    if "command" not in entry or not isinstance(entry["command"], str):
        raise KeyError("Expected 'command' field (string).")
    return entry["command"]


def _get_label(entry: Dict[str, Any]) -> int:
    """
    The label is in field 'label' (true/false).
    Accept bool or strings 'true'/'false' (case-insensitive) for robustness.
    Returns int(0/1).
    """
    if "label" not in entry:
        raise KeyError("Expected 'label' field.")

    val = entry["label"]
    if isinstance(val, bool):
        return int(val)

    if isinstance(val, str):
        v = val.strip().lower()
        if v == "true":
            return 1
        if v == "false":
            return 0

    if isinstance(val, int):
        return 1 if val != 0 else 0

    raise ValueError(f"Unrecognized label value for 'label': {val!r}")


def _get_category(entry: Dict[str, Any]) -> Optional[str]:
    return entry.get("category")


def _get_obfuscation_level(entry: Dict[str, Any]) -> Optional[str]:
    return entry.get("obfuscation_level")


def load_dataset(
    jsonl_path: str,
    seed: int = 42,
    train_ratio: float = 0.7,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Load dataset and return (train_rows, test_rows) with stratified split on 'label'.

    Each returned row has:
      - id: int
      - text: str        (from 'command')
      - label: int (0/1) (from 'label')
      - category: Optional[str]
      - obfuscation_level: Optional[str]
    """
    raw = read_jsonl(jsonl_path)

    examples: List[Dict[str, Any]] = []
    for i, e in enumerate(raw):
        try:
            text = _get_text(e)
            label = _get_label(e)
            category = _get_category(e)
            obf = _get_obfuscation_level(e)
            examples.append(
                {
                    "id": i,
                    "text": text,
                    "label": label,
                    "category": category,
                    "obfuscation_level": obf,
                }
            )
        except Exception as ex:
            # Skip malformed rows (explicit so failures are visible)
            print(f"[WARN] Skipping row {i}: {ex}")
            continue

    if not examples:
        return [], []

    # Stratified split on label
    test_size = max(0.0, 1.0 - train_ratio)
    labels = [ex["label"] for ex in examples]

    # Check stratification feasibility: need >= 2 classes and enough samples
    can_stratify = len(set(labels)) >= 2
    if can_stratify:
        try:
            train_idx, test_idx = train_test_split(
                list(range(len(examples))),
                test_size=test_size,
                random_state=seed,
                stratify=labels,
                shuffle=True,
            )
        except ValueError as e:
            print(f"[WARN] Stratified split failed ({e}); falling back to random split.")
            can_stratify = False

    if not can_stratify:
        rng = random.Random(seed)
        idx = list(range(len(examples)))
        rng.shuffle(idx)
        split = int(len(idx) * train_ratio)
        train_idx, test_idx = idx[:split], idx[split:]

    train_rows = [examples[i] for i in train_idx]
    test_rows = [examples[i] for i in test_idx]
    return train_rows, test_rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
