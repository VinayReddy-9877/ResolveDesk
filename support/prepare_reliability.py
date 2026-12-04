"""Create fresh, blind human-review splits from the original test partition.

No model predictions or weak labels are written to the review files.
Run once from the repository: python -m support.prepare_reliability
"""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from support.data import normalize
from support.settings import DATA, REAL_INTENTS

SEED = 20261204
DEV_SIZE = 100
TEST_SIZE = 150


def read_rows(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            yield from csv.DictReader(file)
    else:
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)


def group_and_text(row, path, allow_missing_group=False):
    group = str(row.get("group_id") or "").strip()
    text = row.get("text")
    if not isinstance(text, str):
        raise ValueError(f"Missing text in {path}; fields: {sorted(row)}")
    key = normalize(text)
    if not key:
        raise ValueError(f"Empty normalized text in {path}")
    if not group or group.lower() in ("none", "nan"):
        if not allow_missing_group:
            raise ValueError(f"Missing group_id in {path}; fields: {sorted(row)}")
        group = None
    return group, key


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(data=DATA, dev_size=DEV_SIZE, test_size=TEST_SIZE):
    data = Path(data)
    outputs = [data / name for name in (
        "reliability_dev.csv", "reliability_test.csv", "reliability_manifest.json"
    )]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Review splits already exist. Do not overwrite or resample them.")
    if dev_size < 1 or test_size < 1:
        raise ValueError("Split sizes must be positive")
    required = [data / name for name in (
        "domain_pretraining/train.jsonl",
        "real/train.jsonl", "real/validation.jsonl",
        "real_expanded/train.jsonl", "real_expanded/validation.jsonl",
        "independent_test.csv", "independent_test_ai_assisted.csv",
        "annotation_pilot.csv", "label_review.csv",
    )]
    source = data / "real_candidates.csv"
    candidate_rows = list(read_rows(source))
    groups_by_text = defaultdict(set)
    partitions = defaultdict(set)
    seen_groups, seen_texts = set(), set()
    hashes = {}
    counts = Counter()
    for row in candidate_rows:
        split = row.get("split")
        if split not in {"train", "validation", "test", "val"}:
            raise ValueError(f"Unrecognized candidate split: {split!r}")
        group, key = group_and_text(row, source)
        partitions[group].add("validation" if split == "val" else split)
        groups_by_text[key].add(group)
        # Conservatively exclude every non-test candidate, not just trained rows.
        if split != "test":
            seen_groups.add(group)
            seen_texts.add(key)
    if any(len(splits) != 1 for splits in partitions.values()):
        raise ValueError("Original candidate partition contains customer-group overlap")

    # DAPT text-only records must be mapped back to all matching customer groups.
    # Never silently skip an exclusion record with missing provenance.
    for path in required:
        count = recovered = 0
        for row in read_rows(path):
            group, key = group_and_text(row, path, allow_missing_group=True)
            if group is None:
                matches = groups_by_text.get(key)
                if not matches:
                    raise ValueError(
                        f"Cannot recover customer group in {path} at record {count + 1}; "
                        "sampling stopped to prevent leakage."
                    )
                seen_groups.update(matches)
                recovered += 1
            else:
                seen_groups.add(group)
            # Exclude all groups with matching text, even if the record has a group.
            seen_groups.update(groups_by_text.get(key, ()))
            seen_texts.add(key)
            count += 1
        if count == 0:
            raise ValueError(f"Empty exclusion file: {path}")
        hashes[str(path.relative_to(data))] = {
            "rows": count, "sha256": sha256(path), "group_recoveries": recovered
        }
        print(f"Checked {path.relative_to(data)}: {count} rows; recovered groups: {recovered}")

    by_group = defaultdict(list)
    for row in candidate_rows:
        if row["split"] != "test":
            continue
        group, key = group_and_text(row, source)
        counts["original_test_rows"] += 1
        if group in seen_groups or key in seen_texts:
            counts["previous_group_or_text_excluded"] += 1
            continue
        tweet_id = str(row.get("tweet_id", "")).strip()
        if not tweet_id:
            raise ValueError("Candidate missing tweet_id")
        by_group[group].append((tweet_id, row["text"], key))

    rng = random.Random(SEED)
    groups = sorted(by_group)
    rng.shuffle(groups)
    chosen = []
    used_keys, used_ids = set(), set()
    for group in groups:
        options = sorted(by_group[group])
        rng.shuffle(options)
        for tweet_id, text, key in options:
            if key in used_keys or tweet_id in used_ids:
                continue
            chosen.append({"tweet_id": tweet_id, "group_id": group, "text": text,
                           "human_intents": "", "review_status": "pending"})
            used_keys.add(key)
            used_ids.add(tweet_id)
            break
        if len(chosen) == dev_size + test_size:
            break
    if len(chosen) != dev_size + test_size:
        raise ValueError("Not enough fresh, unique test-partition groups")
    assert len({r["group_id"] for r in chosen}) == len(chosen)
    assert not ({r["group_id"] for r in chosen} & seen_groups)
    assert not (used_keys & seen_texts)

    fields = ["tweet_id", "group_id", "text", "human_intents", "review_status"]
    splits = {"dev": chosen[:dev_size], "test": chosen[dev_size:]}
    # Record row identities separately from editable human labels.
    manifest = {
        "sampling": "randomized_customer_groups_one_message_per_group",
        "seed": SEED,
        "source_partition": "test",
        "excludes_all_non_test_candidate_groups_and_texts": True,
        "source_sha256": sha256(source),
        "exclusion_files": hashes,
        "candidate_counts": dict(counts),
        "eligible_groups_before_deduplication": len(groups),
        "labels": sorted(REAL_INTENTS),
        "splits": {},
    }
    for name, rows in splits.items():
        path = outputs[0 if name == "dev" else 1]
        with path.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        manifest["splits"][name] = {
            "rows": len(rows), "initial_sha256": sha256(path),
            "identities": [{"tweet_id": r["tweet_id"], "group_id": r["group_id"],
                            "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()}
                           for r in rows],
        }
    with outputs[2].open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    print(f"Development review: {dev_size} messages")
    print(f"Untouched final test: {test_size} messages")
    print("Customer-group overlap with known training/validation/earlier test: 0")
    print("Normalized-text overlap with those files: 0")
    print("Development/final-test customer-group and normalized-text overlap: 0")
    print("No labels or model suggestions generated.")
    print("Review only reliability_dev.csv first; keep reliability_test.csv untouched.")


if __name__ == "__main__":
    prepare()
