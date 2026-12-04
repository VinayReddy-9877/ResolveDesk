
from collections import Counter

import pytest

from support.data import normalize, prepare, read_split
from support.models import BaselineModel
from support.settings import INTENTS
from support.train import encode_example, train_baseline


def rows():
    records = []

    for intent, category in INTENTS.items():
        for i in range(10):
            records.append({
                "instruction": f"{intent} sample {i}",
                "intent": intent,
                "category": category,
            })

    return records


def test_splits_are_reproducible_and_disjoint(tmp_path):
    original = rows()

    duplicate = dict(original[0])
    duplicate["instruction"] = duplicate["instruction"].upper() + "!"
    original.append(duplicate)

    first = prepare(original, tmp_path / "one")
    second = prepare(original, tmp_path / "two")

    assert first == second

    all_ids = []

    for name in ("train", "validation", "test"):
        split = read_split(name, tmp_path / "one")

        counts = Counter(row["intent"] for row in split)

        assert set(counts) == set(INTENTS)

        all_ids.extend(row["id"] for row in split)

    assert len(all_ids) == 270
    assert len(set(all_ids)) == 270
    assert first["raw_rows"] == 271


def test_conflicting_labels_removed(tmp_path):
    original = rows()

    conflict = dict(original[0])
    conflict["intent"] = "track_order"
    conflict["category"] = "ORDER"

    original.append(conflict)

    manifest = prepare(original, tmp_path)

    assert manifest["conflicting_rows_removed"] == 2
    assert manifest["unique_eligible_rows"] == 269


def test_assistant_only_loss():
    class Tokenizer:
        def apply_chat_template(
            self, chat, tokenize, add_generation_prompt,
            return_dict=False,
        ):
            if add_generation_prompt:
                return [1, 2, 3]

            return [1, 2, 3, 4, 5]

    row = {
        "text": "Where is my order?",
        "intent": "track_order",
    }

    record = encode_example(row, Tokenizer())

    assert record["input_ids"] == [1, 2, 3, 4, 5]
    assert record["attention_mask"] == [1, 1, 1, 1, 1]
    assert record["labels"] == [-100, -100, -100, 4, 5]


def test_split_integrity(tmp_path):
    prepare(rows(), tmp_path)

    path = tmp_path / "test.jsonl"

    with path.open("a", encoding="utf-8") as file:
        file.write("changed")

    with pytest.raises(ValueError, match="split has changed"):
        read_split("test", tmp_path)


def test_baseline_roundtrip(tmp_path):
    prepare(rows(), tmp_path)

    path = tmp_path / "baseline.joblib"

    train_baseline(tmp_path, path)

    model = BaselineModel(path)
    prediction, valid = model.predict("track_order sample 99")

    assert valid
    assert prediction in INTENTS
    assert path.exists()
    assert path.with_suffix(".json").exists()


def test_normalize():
    assert normalize("  Track MY order!! ") == "track my order"
    assert normalize("Refund, please.") == "refund please"
    assert normalize("   ") == ""


