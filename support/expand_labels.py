import argparse
import json
from copy import deepcopy

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from support.data import normalize, read_split
from support.settings import DATA, SEED


MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"

INTENT_DESCRIPTIONS = {
    "cancel_order": "The customer wants to cancel an order.",
    "change_shipping_address": "The customer wants to change the shipping address.",
    "delivered_but_not_received": "The package was marked delivered but was not received.",
    "delivery_delay": "The customer reports a delayed delivery.",
    "exchange_item": "The customer wants a replacement or exchange.",
    "get_refund": "The customer requests their money back.",
    "order_not_received": "The customer has not received their order.",
    "payment_issue": "The customer reports a payment or transaction problem.",
    "product_condition_issue": "The customer received a damaged, defective or used product.",
    "recover_password": "The customer has trouble recovering or resetting a password.",
    "return_item": "The customer wants to return a product.",
    "subscription_billing": "The customer reports a membership or subscription charge.",
    "track_order": "The customer asks about the location or status of an order.",
    "track_refund": "The customer asks about a pending or previously promised refund.",
}


def load_requests():
    df = pd.read_csv(DATA / "real_candidates.csv").fillna("")
    review = pd.read_csv(DATA / "label_review.csv")
    validation = read_split("validation", DATA / "real")

    excluded = set(review["group_id"].astype(str))
    excluded.update(str(row["group_id"]) for row in validation)

    df["normalized"] = df["text"].map(normalize)
    unique = ~df["normalized"].duplicated(keep=False)

    pool = df[
        df["split"].eq("train")
        & df["candidate_intents"].eq("")
        & ~df["group_id"].astype(str).isin(excluded)
        & unique
        & df["normalized"].ne("")
    ].copy()

    return pool.sample(frac=1, random_state=SEED)


@torch.inference_mode()
def classify(texts, tokenizer, model, cpu_model, entailment_id, batch_size):
    hypotheses = list(INTENT_DESCRIPTIONS.values())

    premises = [text for text in texts for _ in hypotheses]
    descriptions = hypotheses * len(texts)

    device = next(model.parameters()).device
    scores = []
    fallbacks = 0

    for start in range(0, len(premises), batch_size):
        end = start + batch_size

        inputs = tokenizer(
            premises[start:end],
            descriptions[start:end],
            padding=True,
            truncation="only_first",
            max_length=192,
            return_tensors="pt",
        )

        model_inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        logits = model(**model_inputs).logits.float()

        # Retry invalid GPU predictions on CPU.
        if device.type == "cuda" and not torch.isfinite(logits).all():
            fallbacks += 1
            tqdm.write(f"CPU fallback: batch {start}:{end}")
            logits = cpu_model(**inputs).logits.float()

        if not torch.isfinite(logits).all():
            raise RuntimeError(
                f"Invalid logits in batch {start}:{end}"
            )

        probabilities = logits.softmax(dim=-1)

        if not torch.isfinite(probabilities).all():
            raise RuntimeError(
                f"Invalid probabilities in batch {start}:{end}"
            )

        scores.extend(
            probabilities[:, entailment_id].cpu().tolist()
        )

    scores = torch.tensor(scores).reshape(
        len(texts), len(hypotheses)
    ).numpy()

    return scores, fallbacks


def main(limit, batch_size, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    torch.set_float32_matmul_precision("highest")

    pool = load_requests().head(limit)
    output = DATA / "teacher_scores.csv"

    completed = set()
    total_fallbacks = 0

    if output.exists():
        previous = pd.read_csv(output, dtype={"tweet_id": str})
        completed = set(previous["tweet_id"])

    pool = pool[
        ~pool["tweet_id"].astype(str).isin(completed)
    ]

    print("Previously scored:", len(completed))
    print("Remaining requests:", len(pool))

    if not pool.empty:
        tokenizer = AutoTokenizer.from_pretrained(MODEL)

        cpu_model = AutoModelForSequenceClassification.from_pretrained(
            MODEL,
            dtype=torch.float32,
            attn_implementation="eager",
        ).eval()

        model = (
            deepcopy(cpu_model).to("cuda").eval()
            if device == "cuda"
            else cpu_model
        )

        print("Model dtype:", next(model.parameters()).dtype)
        print("Device:", device)

        if device == "cuda":
            print("GPU:", torch.cuda.get_device_name(0))
        else:
            print("CPU threads:", torch.get_num_threads())

        entailment_id = next(
            int(index)
            for index, label in model.config.id2label.items()
            if label.lower() == "entailment"
        )

        labels = list(INTENT_DESCRIPTIONS)
        revision = getattr(model.config, "_commit_hash", None)

        # Save completed batches so interrupted runs can resume.
        for start in tqdm(range(0, len(pool), 16)):
            batch = pool.iloc[start:start + 16]

            scores, fallbacks = classify(
                batch["text"].tolist(),
                tokenizer,
                model,
                cpu_model,
                entailment_id,
                batch_size,
            )

            total_fallbacks += fallbacks
            records = []

            for row, values in zip(
                batch.itertuples(index=False), scores
            ):
                intents = [
                    label
                    for label, score in zip(labels, values)
                    if score >= 0.80
                ]

                records.append({
                    "tweet_id": row.tweet_id,
                    "group_id": row.group_id,
                    "teacher_intents": "|".join(intents),
                    "confidence": float(values.max()),
                    "scores": json.dumps({
                        label: round(float(score), 5)
                        for label, score in zip(labels, values)
                    }),
                    "label_source": "deberta_zero_shot",
                    "model_revision": revision,
                })

            pd.DataFrame(records).to_csv(
                output,
                mode="a",
                header=not output.exists(),
                index=False,
            )

    if not output.exists():
        print("No predictions saved.")
        return

    results = pd.read_csv(output).fillna("")

    print("\nScored requests:", len(results))
    print("CPU fallback batches this run:", total_fallbacks)

    for threshold in [0.70, 0.80, 0.90, 0.95]:
        print(
            f"Score >= {threshold}:",
            results["confidence"].ge(threshold).sum(),
        )

    print("\nCandidate intent distribution:")

    print(
        results["teacher_intents"]
        .str.split("|")
        .explode()
        .replace("", pd.NA)
        .value_counts()
    )

    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    args = parser.parse_args()

    if args.limit < 1 or args.batch_size < 1:
        parser.error("Limit and batch size must be positive")

    main(args.limit, args.batch_size, args.device)


    