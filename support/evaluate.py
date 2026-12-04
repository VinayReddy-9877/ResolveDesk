
import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from support.data import read_split
from support.models import load_model
from support.settings import ARTIFACTS, DATA, MODEL

def evaluate(model, rows):
    if not rows:
        raise ValueError("No evaluation examples")

    # Warm up the model before measuring inference time.
    model.predict(rows[0]["text"])

    predictions = []

    for row in rows:
        start = time.perf_counter()

        intent, valid = model.predict(row["text"])

        latency = (time.perf_counter() - start) * 1000

        predictions.append({
            "id": row["id"],
            "actual": row["intent"],
            "predicted": intent,
            "valid": valid,
            "latency_ms": latency,
        })

    actual = [row["actual"] for row in predictions]
    predicted = [row["predicted"] for row in predictions]

    labels = sorted(set(actual))
    confusion_labels = sorted(set(actual) | set(predicted) | {"unknown"})

    latencies = sorted(row["latency_ms"] for row in predictions)
    total_time = sum(latencies)
    p95_index = math.ceil(0.95 * len(latencies)) - 1

    metrics = {
        "model": model.name,
        "rows": len(rows),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(
            actual, predicted,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "valid_output_rate": sum(
            row["valid"] for row in predictions
        ) / len(rows),
        "unknown_rate": predicted.count("unknown") / len(rows),
        "mean_latency_ms": statistics.mean(latencies),
        "p95_latency_ms": latencies[p95_index],
        "throughput_per_second": (
            1000 * len(rows) / total_time if total_time else None
        ),
        "per_class": classification_report(
            actual, predicted,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_labels": confusion_labels,
        "confusion_matrix": confusion_matrix(
            actual, predicted,
            labels=confusion_labels,
        ).tolist(),
    }

    return metrics, predictions

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate model accuracy and inference performance."
    )

    parser.add_argument(
        "method",
        choices=["baseline", "zero-shot", "few-shot", "lora", "4bit"],
    )

    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision")

    parser.add_argument(
        "--adapter", type=Path,
        default=ARTIFACTS / "adapter",
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test",
    )

    parser.add_argument("--per-intent", type=int, default=0)

    parser.add_argument(
        "--run", default="default",
        help="Name used to identify the evaluation run",
    )

    args = parser.parse_args()

    if args.per_intent < 0:
        parser.error("--per-intent cannot be negative")

    if not args.run.replace("-", "").replace("_", "").isalnum():
        parser.error("Use a simple run name")

    rows = read_split(args.split)

    if args.per_intent:
        counts = Counter()
        selected = []

        for row in rows:
            intent = row["intent"]

            if counts[intent] < args.per_intent:
                selected.append(row)
                counts[intent] += 1

        rows = selected

    manifest = json.loads(
        (DATA / "manifest.json").read_text(encoding="utf-8")
    )

    # Check that the trained model uses the same dataset splits.
    if args.method == "baseline":
        training_data = json.loads(
            (ARTIFACTS / "baseline.json").read_text(encoding="utf-8")
        )

    elif args.method in ("lora", "4bit"):
        training = json.loads(
            (args.adapter / "training.json").read_text(encoding="utf-8")
        )

        training_data = training["dataset"]

        if (
            args.model != training["model"]
            or args.revision != training["revision"]
        ):
            parser.error(
                "Use the base model and revision used during training"
            )

    else:
        training_data = manifest

    if training_data["splits"] != manifest["splits"]:
        parser.error(
            "Dataset splits have changed since training"
        )

    model = load_model(
        args.method, args.model, args.adapter, args.revision
    )

    cuda_available = (
        hasattr(model, "torch")
        and model.torch.cuda.is_available()
    )

    if cuda_available:
        model.torch.cuda.reset_peak_memory_stats()

    metrics, predictions = evaluate(model, rows)

    if cuda_available:
        metrics["peak_cuda_allocated_mb"] = (
            model.torch.cuda.max_memory_allocated() / 1024**2
        )
        device = model.torch.cuda.get_device_name(0)
    else:
        device = "CPU"

    sample_ids = "\n".join(row["id"] for row in rows)
    sample_hash = hashlib.sha256(sample_ids.encode()).hexdigest()

    metrics.update({
        "split": args.split,
        "per_intent_limit": args.per_intent,
        "base_model": args.model,
        "revision": args.revision,
        "dataset": manifest,
        "sample_sha256": sample_hash,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "adapter": (
            str(args.adapter)
            if args.method in ("lora", "4bit")
            else None
        ),
    })

    output = ARTIFACTS / "evaluation"
    output.mkdir(parents=True, exist_ok=True)

    name = f"{args.method}-{args.split}-{args.run}"

    (output / f"{name}.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    with (output / f"{name}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(predictions[0])
        )
        writer.writeheader()
        writer.writerows(predictions)

    summary = {
        "rows": metrics["rows"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "valid_output_rate": metrics["valid_output_rate"],
        "p95_latency_ms": metrics["p95_latency_ms"],
    }

    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()


    