import pandas as pd
import re
import os
from collections import Counter
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_JSON = os.path.join(PROJECT_ROOT, "data", "News_Category_Dataset_v3.json")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "data", "processed_news.csv")

SELECTED_CATEGORIES = [
    "POLITICS",
    "BUSINESS",
    "SPORTS",
    "TECH",
    "ENTERTAINMENT",
    "WORLD NEWS",
    "SCIENCE",
    "ENVIRONMENT",
    "MEDIA",
    "IMPACT"
]

MIN_TEXT_LENGTH = 5

def clean_text(text: str) -> str:
    """Basic text cleaning for ML models"""

    if not isinstance(text, str):
        return ""

    text = text.lower()

    # remove non letters
    text = re.sub(r"[^a-zA-Z ]", " ", text)

    # normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def load_and_prepare():

    print("Loading dataset...")

    df = pd.read_json(INPUT_JSON, lines=True)

    print("Total rows:", len(df))

    # normalize categories
    df["category"] = df["category"].astype(str).str.upper()

    print("\nOriginal Category Distribution:")
    counts = Counter(df["category"])
    for cat, count in counts.most_common(15):
        print(cat, ":", count)

    # filter selected categories
    df = df[df["category"].isin(SELECTED_CATEGORIES)].copy()

    print("\nRows after category filtering:", len(df))

    # combine text fields
    df["headline"] = df["headline"].fillna("").astype(str)
    df["short_description"] = df["short_description"].fillna("").astype(str)

    df["text_raw"] = (df["headline"] + " " + df["short_description"]).str.strip()

    # clean text
    tqdm.pandas(desc="Cleaning text")
    df["text"] = df["text_raw"].progress_apply(clean_text)

    # count words
    df["text_len"] = df["text"].str.split().str.len()

    # remove very short text
    df = df[df["text_len"] >= MIN_TEXT_LENGTH].copy()

    print(f"\nAfter min length filter ({MIN_TEXT_LENGTH} words): {len(df)} rows")

    # remove duplicates
    before = len(df)

    df = df.drop_duplicates(subset=["text"])

    print("Duplicates removed:", before - len(df))

    final_counts = Counter(df["category"])
    for cat, count in final_counts.items():
        print(cat, ":", count)

    # save dataset
    df_out = df[["text", "category"]].rename(columns={"category": "label"})

    print("\nSaving cleaned dataset to:", OUTPUT_CSV)

    df_out.to_csv(OUTPUT_CSV, index=False)

    return df_out


if __name__ == "__main__":

    df_processed = load_and_prepare()

    print("\nFinal dataset shape:", df_processed.shape)