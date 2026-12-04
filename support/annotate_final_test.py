"""Blind manual annotation of the reserved reliability test."""
import csv
import os
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = DATA / "reliability_test.csv"
OUTPUT = DATA / "reliability_test_human.csv"
LABELS = [
    ("cancel_order", "Request to cancel an order"),
    ("change_shipping_address", "Change the delivery address"),
    ("delivered_but_not_received", "Marked delivered, but not received"),
    ("delivery_delay", "Late delivery or missed promised delivery time"),
    ("exchange_item", "Request to exchange a product"),
    ("get_refund", "Request a refund"),
    ("order_not_received", "Expected order has not arrived"),
    ("payment_issue", "Payment failure or incorrect charge"),
    ("product_condition_issue", "Damaged, defective or incorrect product"),
    ("recover_password", "Password recovery"),
    ("return_item", "Request to return a product"),
    ("subscription_billing", "Subscription billing or charge issue"),
    ("track_order", "Request for order or shipment status"),
    ("track_refund", "Request for status of an existing refund"),
]
FIELDS = ["tweet_id", "group_id", "text", "human_intents", "review_status"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def save_rows(rows, path):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_rows():
    original = read_rows(SOURCE)
    if len(original) != 150 or len({r["tweet_id"] for r in original}) != 150:
        raise ValueError("Expected 150 unique test messages")
    rows = read_rows(OUTPUT) if OUTPUT.exists() else original
    identity = lambda rs: [(r["tweet_id"], r["group_id"], r["text"]) for r in rs]
    if identity(rows) != identity(original):
        raise ValueError("The annotation copy differs from the original test data. No changes saved.")
    allowed = {label for label, _ in LABELS}
    for r in rows:
        status, value = r["review_status"], r["human_intents"]
        if status == "reviewed":
            if value != "unknown" and (not value or not set(value.split(",")) <= allowed):
                raise ValueError(f"Invalid saved labels for {r['tweet_id']}")
        elif status not in {"pending", "ambiguous"} or value:
            raise ValueError(f"Invalid annotation status for {r['tweet_id']}")
    return rows


def parse_answer(answer):
    answer = answer.strip().lower()
    if answer == "0":
        return "unknown", "reviewed"
    if answer == "a":
        return "", "ambiguous"
    numbers = [int(v) for v in answer.replace(",", " ").split()]
    if not numbers or any(n < 1 or n > len(LABELS) for n in numbers):
        raise ValueError("Enter one or more numbers from 1 to 14, 0, or a.")
    return ",".join(sorted({LABELS[n - 1][0] for n in numbers})), "reviewed"


def show_menu():
    for i, (label, meaning) in enumerate(LABELS, 1):
        print(f"{i:2}. {label:28} {meaning}")
    print(" 0. unknown (clearly outside supported intents)")
    print(" a. ambiguous (unclear or language you cannot understand)")
    print(" m. show menu | b. revise previous message | q. save and quit")
    print("Multiple intents: enter numbers separated by commas, e.g. 4,7.")
    print("Use both 4 and 7 if late delivery AND non-arrival are explicit.")
    print("Use 3 for marked-delivered-but-missing, not 7 for the same event.")
    print("Use 8 and 12 together if both a payment problem and subscription billing are explicit.")


def main():
    rows = load_rows()
    if not OUTPUT.exists():
        save_rows(rows, OUTPUT)
    index = next((i for i, row in enumerate(rows) if row["review_status"] == "pending"), len(rows))
    show_menu()
    try:
        while index < len(rows):
            row = rows[index]
            completed = sum(r["review_status"] != "pending" for r in rows)
            print(f"\n--- Message {index + 1}/{len(rows)} | Reviewed or flagged: {completed} ---")
            print(row["text"])
            if row["review_status"] != "pending":
                print("Current annotation:", row["human_intents"] or row["review_status"])
            answer = input("Intent number(s): ").strip().lower()
            if answer == "q":
                break
            if answer == "m":
                show_menu()
                continue
            if answer == "b":
                index = max(0, index - 1)
                continue
            try:
                value, status = parse_answer(answer)
            except ValueError:
                print("Invalid input. Use 1-14, comma-separated numbers, 0, a, m, b or q.")
                continue
            row["human_intents"], row["review_status"] = value, status
            save_rows(rows, OUTPUT)
            index += 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Previously entered annotations are saved.")
    print("\nReviewed:", sum(r["review_status"] == "reviewed" for r in rows))
    print("Ambiguous:", sum(r["review_status"] == "ambiguous" for r in rows))
    print("Pending:", sum(r["review_status"] == "pending" for r in rows))
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
