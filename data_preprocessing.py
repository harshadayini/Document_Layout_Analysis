"""
Pre‑process UserBehavior file (with header row)

Input  : new_data.csv
Output : processed/train.csv , processed/test.csv  (+ pickled encoders)
Label  : 1 if Behavior type == 'buy' else 0
"""

import argparse, os, pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def preprocess(input_csv: str,
               output_dir: str = "processed",
               test_size: float = .2,
               random_state: int = 42) -> None:

    # 1. load
    df = pd.read_csv(input_csv)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # 2. binary label
    df["label"] = (df["behavior_type"] == "buy").astype("int8")

    # 3. encode user / item / category
    encoders = {}
    for col in ["user_id", "item_id", "category_id"]:
        enc = LabelEncoder().fit(df[col])
        df[col.replace("_id", "")] = enc.transform(df[col]).astype("int32")
        encoders[col] = enc

    # 4. split
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=random_state
    )

    # 5. save
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    test_df.to_csv(f"{output_dir}/test.csv", index=False)
    for name, enc in encoders.items():
        with open(f"{output_dir}/{name}_enc.pkl", "wb") as f:
            pickle.dump(enc, f)

    print(f"✓ preprocessing done  train:{train_df.shape}  test:{test_df.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", default="new_data.csv")
    ap.add_argument("--output_dir", default="processed")
    ap.add_argument("--test_size", type=float, default=.2)
    args = ap.parse_args()
    preprocess(**vars(args))
