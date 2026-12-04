import gc
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from support.train import real_messages

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATA = Path("data/independent_test_ai_assisted.csv")
OUTPUT = Path("artifacts/llm_heldout_ai_assisted.json")
BATCH_SIZE = 8


def parse_prediction(response, labels):
    try:
        result = json.loads(response)
        intents = result.get("intents") if isinstance(result, dict) else None
        if isinstance(intents, list) and all(
            isinstance(intent, str) and intent in labels for intent in intents
        ):
            return sorted(set(intents)), True
    except (ValueError, TypeError):
        pass
    return [], False


def score(rows, predictions, valid, labels):
    known = [i for i, row in enumerate(rows) if row["intents"] != ["unknown"]]
    unknown = [i for i, row in enumerate(rows) if row["intents"] == ["unknown"]]
    encoder = MultiLabelBinarizer(classes=labels)
    encoder.fit([labels])
    actual = encoder.transform([rows[i]["intents"] for i in known])
    predicted = encoder.transform([predictions[i] for i in known])
    support = actual.sum(axis=0)
    per_intent = f1_score(actual, predicted, average=None, zero_division=0)
    present = support > 0
    return {
        "supported_examples": len(known),
        "unknown_examples": len(unknown),
        "exact_match": float(accuracy_score(actual, predicted)),
        "micro_f1": float(f1_score(actual, predicted, average="micro", zero_division=0)),
        "macro_f1_present_intents": float(per_intent[present].mean()),
        "macro_f1_all_14_intents": float(per_intent.mean()),
        "supported_valid_json_rate": sum(valid[i] for i in known) / len(known),
        "unknown_valid_empty_rate": sum(valid[i] and not predictions[i] for i in unknown) / len(unknown),
        "unknown_supported_intent_rate": sum(valid[i] and bool(predictions[i]) for i in unknown) / len(unknown),
        "unknown_invalid_output_rate": sum(not valid[i] for i in unknown) / len(unknown),
        "per_intent": {
            label: {"support": int(n), "f1": float(f1) if n else None}
            for label, n, f1 in zip(labels, support, per_intent)
        },
    }


def evaluate(name, adapter, quantized, rows, labels, tokenizer):
    print(f"\nEvaluating {name}", flush=True)
    options = {"revision": REVISION, "dtype": torch.float16, "device_map": {"": 0}}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(MODEL, **options)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    model.config.use_cache = True

    predictions, valid = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for offset in tqdm(range(0, len(rows), BATCH_SIZE)):
        batch = rows[offset:offset + BATCH_SIZE]
        prompts = [tokenizer.apply_chat_template(
            real_messages(row["text"], labels), tokenize=False,
            add_generation_prompt=True,
        ) for row in batch]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                           return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=96, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )[:, inputs["input_ids"].shape[1]:]
        for response in tokenizer.batch_decode(generated, skip_special_tokens=True):
            intents, ok = parse_prediction(response, labels)
            predictions.append(intents)
            valid.append(ok)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    metrics = score(rows, predictions, valid, labels)
    metrics.update({
        "model": name,
        "inference_seconds": elapsed,
        "samples_per_second": len(rows) / elapsed,
        "peak_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
    })
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a CUDA GPU before evaluation")
    labels = json.loads(Path("data/real_expanded/manifest.json").read_text())["labels"]
    frame = pd.read_csv(DATA, dtype=str).fillna("")
    assert len(frame) == 150 and frame["group_id"].nunique() == 150
    assert set(frame["annotation_source"]) == {"chatgpt_ai_assisted"}
    assert (frame["ai_review_status"] == "needs_review").sum() == 18
    rows = []
    for row in frame[frame["ai_review_status"] == "suggested"].to_dict("records"):
        intents = sorted(set(part.strip() for part in row["ai_intents"].split(",")))
        assert intents == ["unknown"] or set(intents).issubset(labels)
        rows.append({"text": row["text"], "intents": intents})
    assert len(rows) == 132
    assert sum(row["intents"] == ["unknown"] for row in rows) == 68

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    experiments = [
        ("Zero-shot Qwen", None, False),
        ("Direct LoRA", "artifacts/direct_sft_adapter", False),
        ("Domain + LoRA", "artifacts/domain_sft_adapter", False),
        ("QLoRA", "artifacts/qlora_sft_adapter", True),
    ]
    report = {
        "evaluation_type": "heldout_ai_assisted_not_human_verified",
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "base_model": MODEL,
        "model_revision": REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": BATCH_SIZE,
        "ambiguous_excluded": 18,
        "results": [],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for name, adapter, quantized in experiments:
        gc.collect()
        torch.cuda.empty_cache()
        report["results"].append(evaluate(name, adapter, quantized, rows, labels, tokenizer))
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    columns = ["model", "exact_match", "micro_f1", "macro_f1_present_intents",
               "unknown_supported_intent_rate", "samples_per_second", "peak_allocated_gpu_gib"]
    print(pd.DataFrame(report["results"])[columns].round(4).to_string(index=False))
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
