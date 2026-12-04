"""Diagnose raw classification and guarded routing on the development split.

Run from the project root. Does not load the final test or write to PostgreSQL.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL_INTENTS = {"cancel_order", "get_refund", "track_order", "track_refund", "payment_issue"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_development(root, labels):
    data = root / "data"
    path = data / "reliability_dev_ai_assisted.csv"
    original = read_csv(data / "reliability_dev.csv")
    rows = read_csv(path)
    manifest = json.loads((data / "reliability_manifest.json").read_text(encoding="utf-8"))
    expected = manifest["splits"]["dev"]["identities"]
    identities = lambda items: [
        {"tweet_id": row["tweet_id"], "group_id": row["group_id"],
         "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest()}
        for row in items
    ]
    if len(rows) != 100 or identities(rows) != expected or identities(original) != expected:
        raise ValueError("Development row identities or text changed")
    if set(manifest["labels"]) != set(labels):
        raise ValueError("Manifest labels do not match trained labels")
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated customer group")
    for row in rows:
        if row["label_source"] != "ai_assisted":
            raise ValueError("Unexpected annotation source")
        status = row["ai_review_status"]
        gold = sorted(set(x.strip() for x in row["suggested_intents"].split(",") if x.strip()))
        if status == "supported" and gold and set(gold) <= set(labels):
            row["gold"] = gold
        elif status == "unknown" and gold == ["unknown"]:
            row["gold"] = []
        elif status == "ambiguous" and not gold:
            row["gold"] = None
        else:
            raise ValueError(f"Inconsistent annotation for {row['tweet_id']}")
    return rows, path


def raw_prediction(raw, labels):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return [], False
    if not isinstance(obj, dict) or set(obj) != {"intents"}:
        return [], False
    values = obj["intents"]
    if not isinstance(values, list) or any(not isinstance(x, str) or x not in labels for x in values):
        return [], False
    return sorted(set(values)), True


def ratio(n, d):
    return n / d if d else None


def prf(tp, fp, fn):
    # Zero when a defined class has no correct predictions; null if no observations at all.
    return {"precision": ratio(tp, tp + fp) if tp + fp else 0.0,
            "recall": ratio(tp, tp + fn) if tp + fn else 0.0,
            "f1": ratio(2 * tp, 2 * tp + fp + fn) or 0.0}


def classify_metrics(rows, labels):
    if not rows:
        return None
    counts = {}
    for label in labels:
        tp = sum(label in r["gold"] and label in r["raw_intents"] for r in rows)
        fp = sum(label not in r["gold"] and label in r["raw_intents"] for r in rows)
        fn = sum(label in r["gold"] and label not in r["raw_intents"] for r in rows)
        counts[label] = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                         **prf(tp, fp, fn)}
    micro = prf(*(sum(v[k] for v in counts.values()) for k in ("tp", "fp", "fn")))
    present = [v["f1"] for v in counts.values() if v["support"]]
    exact = sum(r["raw_valid"] and r["raw_intents"] == r["gold"] for r in rows)
    return {"rows": len(rows), "exact_correct": exact, "exact_match": ratio(exact, len(rows)),
            "micro_precision": micro["precision"], "micro_recall": micro["recall"],
            "micro_f1": micro["f1"], "macro_f1_present": ratio(sum(present), len(present)),
            "macro_f1_all_14": ratio(sum(v["f1"] for v in counts.values()), len(labels)),
            "represented_intents": len(present), "valid_output_rate": ratio(sum(r["raw_valid"] for r in rows), len(rows)),
            "per_intent": counts}


def score(rows, labels):
    known = [r for r in rows if r["gold"]]
    unknown = [r for r in rows if not r["gold"]]
    eligible = [r for r in known if len(r["gold"]) == 1 and r["gold"][0] in TOOL_INTENTS]
    proposed = [r for r in rows if r["proposed_tool_intent"] is not None]
    correct = [r for r in proposed if r["gold"] == [r["proposed_tool_intent"]]]
    raw_reject = sum(r["raw_valid"] and not r["raw_intents"] for r in unknown)
    safe = sum(r["proposed_tool_intent"] is None for r in unknown)
    return {
        "supported_raw": classify_metrics(known, labels),
        "all_raw": classify_metrics(rows, labels),
        "unsupported": {
            "rows": len(unknown), "raw_valid_empty": raw_reject,
            "raw_valid_empty_rate": ratio(raw_reject, len(unknown)),
            "raw_invalid": sum(not r["raw_valid"] for r in unknown),
            "raw_forced_supported": sum(r["raw_valid"] and bool(r["raw_intents"]) for r in unknown),
            "no_tool_proposal": safe, "no_tool_proposal_rate": ratio(safe, len(unknown)),
            "incorrect_tool_proposals": len(unknown) - safe,
        },
        "routing": {
            "rows": len(rows), "tool_proposals": len(proposed),
            "correct_single_intent_proposals": len(correct),
            "incorrect_or_multi_intent_proposals": len(proposed) - len(correct),
            "proposal_precision": ratio(len(correct), len(proposed)),
            "single_tool_intent_gold_rows": len(eligible),
            "correct_proposal_coverage": ratio(len(correct), len(eligible)),
            "manual_or_abstained": len(rows) - len(proposed),
            "reasons": dict(Counter(r["routing_reason"] for r in rows)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    os.environ["SUPPORT_DEVICE"] = args.device
    from support.models import ROUTING_RULES, load_model, route_prediction
    from support.settings import REAL_INTENTS, DOMAIN_REVISION
    from support.train import real_messages
    labels = sorted(REAL_INTENTS)
    if set(ROUTING_RULES) != TOOL_INTENTS:
        raise ValueError("Tool routing changed; review evaluation policy before running")
    rows, path = load_development(ROOT, labels)
    adapter = ROOT / "artifacts" / "domain_sft_adapter"
    model = load_model("domain-lora", adapter=adapter)
    import torch
    if model.model.device.type != args.device:
        raise RuntimeError("Unexpected inference device")
    scored = []
    usable = [r for r in rows if r["gold"] is not None]
    start = time.perf_counter()
    for i, row in enumerate(usable, 1):
        # One generation per message: score the raw response and apply existing routing.
        raw = model.generate(real_messages(row["text"], model.labels), max_new_tokens=96)
        intents, valid = raw_prediction(raw, labels)
        routed, route_valid, candidates, reason = route_prediction(raw, row["text"])
        if valid != route_valid or intents != candidates:
            raise RuntimeError("Parser and routing disagree; inspect model implementation")
        proposal = routed if route_valid and routed in TOOL_INTENTS and reason == "explicit_routing_evidence" else None
        scored.append({"tweet_id": row["tweet_id"], "group_id": row["group_id"],
                       "language": row["language"], "gold": row["gold"],
                       "raw_intents": intents, "raw_valid": valid, "routed_intent": routed,
                       "routing_reason": reason, "proposed_tool_intent": proposal,
                       "missing_intents": sorted(set(row["gold"]) - set(intents)),
                       "extra_intents": sorted(set(intents) - set(row["gold"]))})
        if i % 10 == 0 or i == len(usable):
            print(f"Evaluated {i}/{len(usable)}", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    metrics = score(scored, labels)
    by_language = {key: score(group, labels) for key, group in (
        ("english", [r for r in scored if r["language"] == "en"]),
        ("non_english", [r for r in scored if r["language"] != "en"]),
    ) if group}
    report = {
        "evaluation_type": "ai_assisted_development_not_independent_test",
        "model": "domain-lora", "model_revision": DOMAIN_REVISION,
        "dataset_sha256": sha(path), "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
        "models_py_sha256": sha(ROOT / "support" / "models.py"),
        "device": str(model.model.device), "torch_version": str(torch.__version__),
        "rows_total": len(rows), "rows_scored": len(scored), "ambiguous_excluded": len(rows) - len(scored),
        "inference_seconds": elapsed, "metrics": metrics, "by_language": by_language,
        "limitations": ["AI-assisted reference labels, not independent human ground truth",
                        "No-tool proposal measures routing only; no database tools executed",
                        "Single supported tool label used as a proxy for eligible intent, not order eligibility",
                        "Non-English language tags are AI-assisted"],
        "predictions": scored,
    }
    out = ROOT / "artifacts" / "reliability_dev_results.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    concise = {"supported_raw": {k: v for k, v in metrics["supported_raw"].items() if k != "per_intent"},
               "unsupported": metrics["unsupported"], "routing": metrics["routing"],
               "language_counts": {k: v["all_raw"]["rows"] for k, v in by_language.items()}}
    print(json.dumps(concise, indent=2))
    print(f"Saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
