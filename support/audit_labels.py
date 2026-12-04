import pandas as pd

from support.settings import DATA
from support.expand_labels import INTENT_DESCRIPTIONS

FILE = DATA / "teacher_label_audit.csv"

LABELS = ["unknown"] + list(INTENT_DESCRIPTIONS)

def save(df):
    temporary = FILE.with_suffix(".tmp")
    df.to_csv(temporary, index=False)
    temporary.replace(FILE)

def main():
    df = pd.read_csv(
        FILE,
        dtype=str,
    ).fillna("")

    print("\nCustomer Request Label Audit")

    for number, label in enumerate(LABELS):
        description = INTENT_DESCRIPTIONS.get(
            label, "Outside supported intents"
        )
        print(f"{number:2}. {label} - {description}")

    print("\ne = Exclude non-English request")
    print("s = Needs further review")
    print("q = Save and exit")
    print("For multiple intents, enter numbers separated by commas.")

    for index, row in df.iterrows():

        if row["review_status"] != "pending":
            continue

        print("\n" + "=" * 65)
        print(f"Request {index + 1}/{len(df)}")
        print("\n" + row["text"])

        while True:
            answer = input("\nSelect intent: ").strip().lower()

            if answer == "q":
                save(df)
                print("Progress saved.")
                return

            if answer == "e":
                df.at[index, "human_intents"] = ""
                df.at[index, "review_status"] = "excluded"
                df.at[index, "notes"] = "Non-English request"
                break

            if answer == "s":
                df.at[index, "human_intents"] = ""
                df.at[index, "review_status"] = "needs_review"
                break

            try:
                numbers = [
                    int(value.strip())
                    for value in answer.split(",")
                ]

                if any(n < 0 or n >= len(LABELS) for n in numbers):
                    raise ValueError

                if 0 in numbers and len(set(numbers)) > 1:
                    raise ValueError

                intents = sorted({LABELS[n] for n in numbers})

                df.at[index, "human_intents"] = "|".join(intents)
                df.at[index, "review_status"] = "reviewed"
                df.at[index, "notes"] = ""
                break

            except ValueError:
                print("Enter valid intent numbers.")

        save(df)

        remaining = df["review_status"].eq("pending").sum()
        print("Saved. Remaining:", remaining)

    print("\nAudit summary:")
    print(df["review_status"].value_counts())

if __name__ == "__main__":
    main()


    