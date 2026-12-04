import argparse

import pandas as pd

from support.settings import DATA, INTENTS, UNKNOWN

LABELS = [
    UNKNOWN,
    *INTENTS,
    "exchange_item",
    "return_item",
    "order_not_received",
    "delivered_but_not_received",
    "delivery_delay",
    "product_condition_issue",
    "product_specification",
    "technical_requirements",
    "subscription_billing",
]

def select_intent(prompt, optional=False):
    while True:
        choice = input(prompt).strip()

        if optional and not choice:
            return ""

        if choice.isascii() and choice.isdecimal():
            number = int(choice)

            if 0 <= number < len(LABELS):
                return LABELS[number]

        print("Invalid intent number.")

def needs_review():
    while True:
        choice = input("Needs further review? [y/N]: ").strip().lower()

        if choice in {"y", "yes"}:
            return True

        if choice in {"", "n", "no"}:
            return False

        print("Enter y or n.")

def annotate(limit, filename):
    path = DATA / filename
    df = pd.read_csv(path, dtype=str).fillna("")

    if "notes" not in df.columns:
        df["notes"] = ""

    for number, intent in enumerate(LABELS):
        print(f"{number:2}. {intent}")

    pending = df.index[df["review_status"] == "pending"]

    for index in pending[:limit]:
        print("\n" + "-" * 60)
        print(f"Request {index + 1}/{len(df)}")
        print(df.at[index, "text"])

        while True:
            language = input(
                "\nLanguage (en/non_en/uncertain/q): "
            ).strip().lower()

            if language in {"en", "non_en", "uncertain", "q"}:
                break

            print("Invalid language.")

        if language == "q":
            break

        df.at[index, "language"] = language

        if language == "non_en":
            df.at[index, "review_status"] = "excluded"

        elif language == "uncertain":
            df.at[index, "review_status"] = "needs_review"

        else:
            primary = select_intent("Primary intent: ")
            secondary = ""

            if primary != UNKNOWN:
                secondary = select_intent(
                    "Secondary intent (Enter to skip): ",
                    optional=True,
                )

                if secondary in {primary, UNKNOWN}:
                    secondary = ""

            df.at[index, "primary_intent"] = primary
            df.at[index, "secondary_intent"] = secondary
            df.at[index, "notes"] = input(
                "Notes (Enter to skip): "
            ).strip()

            df.at[index, "review_status"] = (
                "needs_review" if needs_review() else "reviewed"
            )

        # Save progress after each request.
        df.to_csv(path, index=False)

    print("\nAnnotation summary:")
    print(df["review_status"].value_counts())

    reviewed = df[df["review_status"] == "reviewed"]

    print("\nIntent distribution:")
    print(reviewed["primary_intent"].value_counts())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=20)

    parser.add_argument(
        "--file",
        choices=["annotation_pilot.csv", "label_review.csv"],
        default="annotation_pilot.csv",
    )

    args = parser.parse_args()

    annotate(args.limit, args.file)


    