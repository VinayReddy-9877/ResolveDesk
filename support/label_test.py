import json
import pandas as pd

path = "data/independent_test.csv"
df = pd.read_csv(path, dtype=str).fillna("")

with open("data/real_expanded/manifest.json") as f:
    labels = json.load(f)["labels"]

labels.append("unknown")

for number, label in enumerate(labels, 1):
    print(f"{number:2}. {label}")

for index, row in df.iterrows():

    if row["review_status"] == "reviewed":
        continue

    print("\n" + "-" * 60)
    print(f"Message {index + 1}/{len(df)}")
    print(row["text"])
    print("-" * 60)

    while True:
        answer = input("Intent number(s), s=skip, q=quit: ").strip()

        if answer == "q":
            raise SystemExit("Progress saved")

        if answer == "s":
            break

        try:
            numbers = [int(n.strip()) for n in answer.split(",")]

            if not all(1 <= n <= len(labels) for n in numbers):
                raise ValueError

            selected = sorted(set(labels[n - 1] for n in numbers))

            if "unknown" in selected and len(selected) > 1:
                raise ValueError

            df.at[index, "human_intents"] = ",".join(selected)
            df.at[index, "review_status"] = "reviewed"

            df.to_csv(path, index=False, encoding="utf-8-sig")

            print("Saved:", ", ".join(selected))
            break

        except ValueError:
            print("Enter valid intent numbers")

print("\nReviewed:", (df["review_status"] == "reviewed").sum())
print("Total:", len(df))
