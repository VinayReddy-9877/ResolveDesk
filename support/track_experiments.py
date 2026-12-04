"""Import completed training and evaluation results into local MLflow."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EXPERIMENT = "Support ticket LLM experiments"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numeric_fields(data):
    return {
        key: value for key, value in data.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    }


def selected_fields(data, keys):
    return {key: data[key] for key in keys if data.get(key) is not None
            and isinstance(data[key], (str, bool, int, float))}


def training_runs():
    path = ARTIFACTS / "qwen_domain_adapter" / "training_metrics.json"
    data = read_json(path)
    params = selected_fields(data, (
        "model", "model_revision", "method", "objective", "dataset_sha256",
        "epochs", "seed", "customer_messages", "corpus_tokens_including_eos",
        "training_sequences", "synthetic_messages",
    ))
    metrics = {k: v for k, v in numeric_fields(data).items() if k not in params}
    yield path, "Domain pretraining", "domain_pretraining", params, metrics, None

    for name, folder in (
        ("Direct LoRA", "direct_sft_adapter"),
        ("Domain + LoRA", "domain_sft_adapter"),
        ("QLoRA", "qlora_sft_adapter"),
    ):
        path = ARTIFACTS / folder / "training.json"
        data = read_json(path)
        params = selected_fields(data, (
            "model", "resolved_model_revision", "training_method", "qlora",
            "epochs", "batch_size", "gradient_accumulation_steps", "learning_rate",
            "lora_rank", "lora_alpha", "lora_dropout", "seed", "train_rows",
            "validation_rows", "trainable_parameters", "total_parameters",
            "trainable_percent", "device",
        ))
        metrics = numeric_fields(data["metrics"])
        metrics.update(numeric_fields(data["validation_metrics"]))
        if "train_loss" not in metrics or "eval_loss" not in metrics:
            raise ValueError(f"Training or evaluation loss missing: {path}")
        yield path, name, "supervised_fine_tuning", params, metrics, None


def evaluation_runs():
    for filename, split in (
        ("llm_validation.json", "weak_label_validation"),
        ("llm_heldout_ai_assisted.json", "ai_assisted_heldout"),
    ):
        path = ARTIFACTS / filename
        report = read_json(path)
        rows = report if isinstance(report, list) else report["results"]
        context = {} if isinstance(report, list) else report
        if len(rows) != 4 or len({row["model"] for row in rows}) != 4:
            raise ValueError(f"Expected four distinct model results: {path}")
        for row in rows:
            params = selected_fields(context, (
                "base_model", "model_revision", "dataset_sha256", "gpu",
                "batch_size", "ambiguous_excluded", "evaluation_type",
            ))
            params["human_verified"] = False
            metrics = numeric_fields(row)
            for key in ("exact_match", "micro_f1"):
                if key not in metrics:
                    raise ValueError(f"Missing {key}: {path}")
            yield path, row["model"], split, params, metrics, row.get("per_intent")


def main():
    import mlflow
    from mlflow import MlflowClient

    # Validate source reports before creating runs. No training is performed.
    runs = list(training_runs()) + list(evaluation_runs())
    uri = "sqlite:///artifacts/mlflow.db"
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT, artifact_location=(ARTIFACTS / "mlflow_artifacts").as_uri()
        )
    else:
        experiment_id = experiment.experiment_id

    for path, name, phase, params, metrics, per_intent in runs:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = hashlib.sha256(f"{digest}:{phase}:{name}".encode()).hexdigest()
        existing = client.search_runs(
            [experiment_id], filter_string=f"tags.import_key = '{key}'",
            max_results=10,
        )
        if any(run.info.status == "FINISHED" for run in existing):
            print(f"Already recorded: {phase} / {name}")
            continue
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"{phase} / {name}"):
            mlflow.set_tags({
                "phase": phase, "model_variant": name,
                "source_file": str(path.relative_to(ROOT)).replace("\\", "/"),
                "source_sha256": digest, "import_key": key,
                "recorded_from_saved_results": "true",
            })
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if per_intent is not None:
                mlflow.log_dict(per_intent, "per_intent.json")
        print(f"Recorded: {phase} / {name}")
    print(f"Verified source records: {len(runs)}")
    print(f"Tracking database: {uri}")


if __name__ == "__main__":
    main()
