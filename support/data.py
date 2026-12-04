import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from support.settings import DATA, DATASET, INTENTS, SEED

def normalize(text):
    text = text.casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())

def prepare(rows, destination, per_intent=0):
    if per_intent != 0 and per_intent < 5:
        raise ValueError("per_intent must be zero or at least five")

    destination.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    raw_count = 0

    for row in rows:
        raw_count += 1

        text = str(row["instruction"] or "").strip()
        intent = str(row["intent"] or "").strip()
        category = str(row["category"] or "").strip()

        key = normalize(text)

        if not key or intent not in INTENTS or not category:
            continue

        groups[key].append({
            "text": text,
            "intent": intent,
            "category": category,
        })

    unique = defaultdict(list)
    conflicts = 0

    # Remove duplicates and discard messages with conflicting labels.
    for key, items in sorted(groups.items()):
        labels = {
            (row["intent"], row["category"])
            for row in items
        }

        if len(labels) != 1:
            conflicts += len(items)
            continue

        row = min(items, key=lambda row: row["text"])
        row["id"] = hashlib.sha256(key.encode()).hexdigest()[:20]

        unique[row["intent"]].append(row)

    missing = set(INTENTS) - set(unique)

    if missing:
        raise ValueError(f"Missing intents: {sorted(missing)}")

    categories = {}

    for intent, records in sorted(unique.items()):
        labels = {row["category"] for row in records}

        if len(labels) != 1:
            raise ValueError(f"Inconsistent categories for {intent}")

        categories[intent] = next(iter(labels))

    rng = random.Random(SEED)

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    # Split each intent separately to preserve class representation.
    for intent, records in sorted(unique.items()):
        rng.shuffle(records)

        if per_intent:
            records = records[:per_intent]

        if len(records) < 5:
            raise ValueError(f"Not enough examples for {intent}")

        split_size = max(1, round(len(records) * 0.15))

        splits["test"].extend(records[:split_size])
        splits["validation"].extend(
            records[split_size:2 * split_size]
        )
        splits["train"].extend(records[2 * split_size:])

    split_info = {}

    for name, records in splits.items():
        rng.shuffle(records)

        path = destination / f"{name}.jsonl"

        with path.open("w", encoding="utf-8") as file:
            for row in records:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

        split_info[name] = {
            "rows": len(records),
            "intents": dict(Counter(row["intent"] for row in records)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    manifest = {
        "source": DATASET,
        "seed": SEED,
        "raw_rows": raw_count,
        "conflicting_rows_removed": conflicts,
        "unique_eligible_rows": sum(
            len(records) for records in unique.values()
        ),
        "per_intent_limit": per_intent,
        "splits": split_info,
        "categories": categories,
    }

    path = destination / "manifest.json"

    path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return manifest

def read_split(name, directory=DATA):
    path = directory / f"{name}.jsonl"
    content = path.read_bytes()

    manifest_path = directory / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    expected_hash = manifest["splits"][name]["sha256"]
    actual_hash = hashlib.sha256(content).hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(
            f"{name} split has changed. Prepare the dataset again."
        )

    return [
        json.loads(line)
        for line in content.decode("utf-8").splitlines()
    ]

def prepare_real(source, destination):
    from langdetect import DetectorFactory, LangDetectException, detect
    from sklearn.model_selection import GroupShuffleSplit

    DetectorFactory.seed = SEED

    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    # The review sample was used to inspect the rules, not to train the model.
    with (source.parent / "label_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        review_groups = {row["group_id"] for row in csv.DictReader(file)}

    keys = Counter(normalize(row["text"]) for row in rows)
    records = []
    counts = Counter()

    for row in rows:
        if row["split"] != "train" or row["group_id"] in review_groups:
            continue

        intents = sorted(set(filter(None, row["candidate_intents"].split("|"))))

        if not intents:
            continue

        text = row["text"].strip()
        key = normalize(text)

        if not key or keys[key] != 1:
            counts["duplicates_removed"] += 1
            continue

        language_text = re.sub(r"\[(?:USER|URL|EMAIL|NUMBER)\]", "", text)

        try:
            english = detect(language_text) == "en"
        except LangDetectException:
            english = False

        if not english:
            counts["language_filtered"] += 1
            continue

        records.append({
            "id": hashlib.sha256(key.encode()).hexdigest()[:20],
            "group_id": row["group_id"],
            "text": text,
            "intents": intents,
            "label_source": "weak_rules",
        })

    # Drop rare classes rather than train a classifier on a handful of examples.
    groups_by_intent = defaultdict(set)

    for row in records:
        for intent in row["intents"]:
            groups_by_intent[intent].add(row["group_id"])

    supported = {
        intent for intent, groups in groups_by_intent.items()
        if len(groups) >= 15
    }

    eligible = [
        row for row in records if set(row["intents"]) <= supported
    ]

    counts["rare_label_rows_removed"] = len(records) - len(eligible)

    if not eligible or len(supported) < 2:
        raise ValueError("Not enough real-data candidates for training")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=SEED
    )

    train_ids, validation_ids = next(splitter.split(
        eligible, groups=[row["group_id"] for row in eligible]
    ))

    splits = {
        "train": [eligible[i] for i in train_ids],
        "validation": [eligible[i] for i in validation_ids],
    }

    train_labels = {
        intent for row in splits["train"] for intent in row["intents"]
    }

    validation_labels = {
        intent for row in splits["validation"] for intent in row["intents"]
    }

    if validation_labels - train_labels:
        raise ValueError("Validation contains labels absent from training")

    destination.mkdir(parents=True, exist_ok=True)
    split_info = {}

    for name, examples in splits.items():
        path = destination / f"{name}.jsonl"

        with path.open("w", encoding="utf-8") as file:
            for row in examples:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

        split_info[name] = {
            "rows": len(examples),
            "customer_groups": len({row["group_id"] for row in examples}),
            "intents": dict(Counter(
                intent for row in examples for intent in row["intents"]
            )),
            "multi_intent_rows": sum(len(row["intents"]) > 1 for row in examples),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    manifest = {
        "source": "Customer Support on Twitter - AmazonHelp subset",
        "source_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": SEED,
        "label_source": "weak_rules",
        "validation_type": "weak_labels_from_training_partition",
        "raw_rows": len(rows),
        "filtered": dict(counts),
        "excluded_review_groups": len(review_groups),
        "dropped_intents": sorted(set(groups_by_intent) - supported),
        "labels": sorted(train_labels),
        "validation_missing_labels": sorted(train_labels - validation_labels),
        "splits": split_info,
    }

    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Prepare customer support data for training."
    )

    parser.add_argument(
        "--csv", type=Path,
        help="Local copy of the original dataset",
    )

    parser.add_argument(
        "--revision", default="main",
        help="Hugging Face dataset revision",
    )

    parser.add_argument(
        "--per-intent", type=int, default=0,
        help="Maximum examples per intent. Zero uses all examples.",
    )

    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()

    if args.real:
        manifest = prepare_real(DATA / "real_candidates.csv", DATA / "real")
        print(json.dumps(manifest, indent=2))
        return

    if args.per_intent != 0 and args.per_intent < 5:
        parser.error("--per-intent must be zero or at least five")

    if args.csv:
        with args.csv.open(encoding="utf-8-sig", newline="") as file:
            rows = csv.DictReader(file)
            manifest = prepare(rows, DATA, args.per_intent)

        manifest["source_file_sha256"] = hashlib.sha256(
            args.csv.read_bytes()
        ).hexdigest()

    else:
        from datasets import load_dataset

        dataset = load_dataset(
            DATASET,
            revision=args.revision,
            split="train",
        )

        manifest = prepare(dataset, DATA, args.per_intent)

        manifest["dataset_revision"] = args.revision
        manifest["dataset_fingerprint"] = dataset._fingerprint

    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    counts = {
        name: info["rows"]
        for name, info in manifest["splits"].items()
    }

    print(json.dumps(counts, indent=2))

if __name__ == "__main__":
    main()


