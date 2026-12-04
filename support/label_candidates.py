import pandas as pd

from support.settings import DATA, SEED

RULES = {
    "exchange_item": r"\b(exchange|replace)\b.{0,40}\b(item|product|order)\b",
    "return_item": r"\b(return|send back)\b.{0,40}\b(item|product|order)\b",
    "order_not_received": r"\b(never arrived|never received|not received|hasn't arrived|didn't arrive)\b",
    "delivered_but_not_received": r"\b(marked|shows|says|updated as)\s+delivered\b",
    "delivery_delay": r"\b(delayed delivery|delivery delay|late delivery|delivery is late)\b",
    "product_condition_issue": r"\b(damaged|broken|defective|faulty)\b",
    "product_specification": r"\b(support 4k|play 4k|product specifications)\b",
    "technical_requirements": r"\b(minimum speed|system requirements|internet speed)\b",
    "subscription_billing": r"\b(charged|charge|billing)\b.{0,60}\b(prime|subscription|membership)\b",
    "cancel_order": r"\bcancel\b.{0,30}\border\b",
    "track_order": r"\b(where is my order|track my order|tracking number)\b",
    "get_refund": r"\b(want a refund|request a refund|refund me|money back)\b",
    "track_refund": r"\b(where is my refund|still waiting for my refund|refund status)\b",
    "payment_issue": r"\b(charged twice|double charge|payment failed|payment declined)\b",
    "recover_password": r"\b(forgot password|reset my password|forgot my password)\b",
    "change_shipping_address": r"\b(change|update)\b.{0,30}\b(shipping address|delivery address)\b",
}

def main():
    df = pd.read_csv(DATA / "amazon_customers.csv")
    pilot = pd.read_csv(DATA / "annotation_pilot.csv")

    # Keep pilot customers separate from future evaluation data.
    df = df[~df["group_id"].isin(pilot["group_id"])].copy()

    groups = (
        df["group_id"]
        .drop_duplicates()
        .sort_values()
        .sample(frac=1, random_state=SEED)
        .tolist()
    )

    train_end = int(len(groups) * 0.70)
    validation_end = int(len(groups) * 0.85)

    df["split"] = "test"

    df.loc[
        df["group_id"].isin(groups[:train_end]), "split"
    ] = "train"

    df.loc[
        df["group_id"].isin(groups[train_end:validation_end]), "split"
    ] = "validation"

    df["candidate_intents"] = ""

    train = df["split"].eq("train")
    text = df["text"].fillna("").str.lower()

    print("Candidate intent counts:\n")

    for intent, pattern in RULES.items():
        matched = train & text.str.contains(pattern, regex=True)

        df.loc[matched, "candidate_intents"] += intent + "|"

        print(f"{intent}: {matched.sum()}")

    df["candidate_intents"] = df["candidate_intents"].str.rstrip("|")

    labelled = df["candidate_intents"].ne("")

    print("\nDataset split:")
    print(df["split"].value_counts())

    print("\nCandidate-labelled requests:", labelled.sum())

    print(
        "Unlabelled training requests:",
        (train & ~labelled).sum()
    )

    print(
        "Multi-intent candidates:",
        df["candidate_intents"].str.contains("|", regex=False).sum()
    )

    df.to_csv(DATA / "real_candidates.csv", index=False)

    print("\nSaved: data/real_candidates.csv")

if __name__ == "__main__":
    main()


    