import argparse
import json
from pathlib import Path

from support.data import read_split
from support.models import messages
from support.settings import ARTIFACTS, DATA, MODEL, SEED


def train_baseline(directory=DATA, output=ARTIFACTS / "baseline.joblib"):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    rows = read_split("train", directory)

    texts = [row["text"] for row in rows]
    labels = [row["intent"] for row in rows]

    model = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
        ),
        LogisticRegression(
            max_iter=1000,
            random_state=SEED,
        ),
    )

    model.fit(texts, labels)

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)

    manifest = (directory / "manifest.json").read_text(
        encoding="utf-8"
    )

    output.with_suffix(".json").write_text(
        manifest,
        encoding="utf-8",
    )

    print(f"Trained baseline on {len(rows)} examples")


def train_real_baseline(directory, output):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, accuracy_score
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MultiLabelBinarizer

    train = read_split("train", directory)
    validation = read_split("validation", directory)

    labels = MultiLabelBinarizer()
    y_train = labels.fit_transform([row["intents"] for row in train])
    y_validation = labels.transform([row["intents"] for row in validation])

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        OneVsRestClassifier(LogisticRegression(
            max_iter=1000, random_state=SEED, class_weight="balanced"
        )),
    )

    model.fit([row["text"] for row in train], y_train)
    predictions = model.predict([row["text"] for row in validation])

    metrics = {
        "validation_type": "weak_labels",
        "train_rows": len(train),
        "validation_rows": len(validation),
        "exact_match": float(accuracy_score(y_validation, predictions)),
        "micro_f1": float(f1_score(
            y_validation, predictions, average="micro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_validation, predictions, average="macro", zero_division=0
        )),
        "labels": labels.classes_.tolist(),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "labels": labels}, output)

    metadata = {
        "metrics": metrics,
        "dataset": json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        ),
    }

    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(json.dumps(metrics, indent=2))


def real_messages(text, labels):
    return [
        {
            "role": "system",
            "content": (
                "Identify the customer support intents in the message. "
                "Return only JSON with an intents array. "
                "Use only these labels: " + ", ".join(labels)
            ),
        },
        {"role": "user", "content": text},
    ]


def encode_example(row, tokenizer, labels=None):
    if labels is None:
        chat = messages(row["text"])
        target = {"intent": row["intent"]}
    else:
        chat = real_messages(row["text"], labels)
        target = {"intents": row["intents"]}

    prefix = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )

    answer = {
        "role": "assistant",
        "content": json.dumps(target),
    }

    full = tokenizer.apply_chat_template(
        chat + [answer],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
    )

    prefix_length = len(prefix)

    if full[:prefix_length] != prefix or len(full) <= prefix_length:
        raise ValueError("Chat template does not match the assistant target")

    if len(full) > 1024:
        raise ValueError("Training example exceeds 1024 tokens")

    # Calculate training loss only on the assistant's response.
    labels = [-100] * prefix_length + full[prefix_length:]

    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": labels,
    }


def train_lora(args):
    import torch
    from datasets import Dataset
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(SEED)

    cuda = torch.cuda.is_available()

    if args.qlora and not cuda:
        raise RuntimeError("QLoRA requires a supported CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
    )

    tokenizer.padding_side = "right"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_options = {"revision": args.revision}

    if args.qlora:
        model_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        model_options["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **model_options,
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    model_revision = getattr(model.config, "_commit_hash", None)

    if args.qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=False,
        )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        task_type="CAUSAL_LM",
    )

    if args.init_adapter:
        metadata = json.loads(
            (args.init_adapter / "training_metrics.json").read_text(
                encoding="utf-8"
            )
        )

        if metadata["model"] != args.model:
            raise ValueError("Adapter base model mismatch")

        if metadata["model_revision"] != model_revision:
            raise ValueError("Adapter model revision mismatch")

        model = PeftModel.from_pretrained(
            model,
            str(args.init_adapter),
            is_trainable=True,
        )
    else:
        model = get_peft_model(model, lora_config)

    trainable_params, total_params = model.get_nb_trainable_parameters()

    trainable_percent = 100 * trainable_params / total_params

    model.print_trainable_parameters()

    directory = args.data_dir or (DATA / "real" if args.real else DATA)
    manifest = json.loads(
        (directory / "manifest.json").read_text(encoding="utf-8")
    )
    labels = manifest["labels"] if args.real else None

    train_rows = read_split("train", directory)
    validation_rows = read_split("validation", directory)

    train_data = Dataset.from_list([
        encode_example(row, tokenizer, labels)
        for row in train_rows
    ])

    validation_data = Dataset.from_list([
        encode_example(row, tokenizer, labels)
        for row in validation_rows
    ])

    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(
            (ARTIFACTS / "mlruns").as_uri()
        )

        mlflow.set_experiment("support-real-intents" if args.real else "support-intent")

    training_args = TrainingArguments(
        output_dir=str(ARTIFACTS / "checkpoints" / args.output.name),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        label_names=["labels"],
        fp16=cuda and not args.qlora,
        seed=SEED,
        report_to=["mlflow"] if args.mlflow else [],
        dataloader_pin_memory=cuda,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=collator,
    )

    result = trainer.train()
    validation_metrics = trainer.evaluate()

    args.output.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)

    metadata = {
        "model": args.model,
        "revision": args.revision,
        "resolved_model_revision": model_revision,
        "qlora": args.qlora,
        "initial_adapter": str(args.init_adapter) if args.init_adapter else None,
        "training_method": "domain_adapted_sft" if args.init_adapter else "direct_sft",
        "optimizer_steps": trainer.state.global_step,
        "completed_epochs": trainer.state.epoch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "seed": SEED,
        "train_rows": len(train_data),
        "validation_rows": len(validation_data),
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_percent": trainable_percent,
        "device": torch.cuda.get_device_name(0) if cuda else "CPU",
        "dataset": manifest,
        "metrics": result.metrics,
        "validation_metrics": validation_metrics,
    }

    (args.output / "training.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"Adapter saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(
        description="Train a baseline model or a LoRA adapter."
    )

    parser.add_argument(
        "method",
        choices=["baseline", "lora"],
    )

    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument("--real", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--mlflow", action="store_true")

    args = parser.parse_args()

    if args.data_dir and (not args.real or args.method != "lora"):
        parser.error("--data-dir requires lora --real")

    if args.init_adapter and (
        args.method != "lora" or not args.real or args.qlora
    ):
        parser.error("--init-adapter requires non-quantized lora --real")

    if args.epochs < 1:
        parser.error("--epochs must be at least one")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least one")

    if args.method == "baseline" and args.qlora:
        parser.error("--qlora can only be used with lora training")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    if args.method == "baseline":
        if args.real:
            train_real_baseline(
                DATA / "real", args.output or ARTIFACTS / "real_baseline.joblib"
            )
        else:
            train_baseline(output=args.output or ARTIFACTS / "baseline.joblib")
    else:
        if args.output is None:
            name = "real_adapter" if args.real else "adapter"
            if args.qlora:
                name += "_qlora"
            args.output = ARTIFACTS / name

        train_lora(args)


if __name__ == "__main__":
    main()


