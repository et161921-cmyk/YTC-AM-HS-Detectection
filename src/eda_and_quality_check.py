"""
Exploratory Data Analysis (EDA) & Data Quality Audit for EBC YouTube Comments.

Checks:
- Dataset shape & missing values
- Label (class) distribution
- Duplicate comments
- Video distribution
- Comment length statistics
- Language distribution (Ethiopic/Amharic vs. Mixed)
- Saves bar charts for the report & presentation
"""

import os
import re
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "data/ebc_comments_normalized_tokenized.csv"
PLOT_DIR = "models"
ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")
LATIN_RE = re.compile(r"[a-zA-Z]")


def classify_language(text: str) -> str:
    s = str(text)
    has_eth = bool(ETHIOPIC_RE.search(s))
    has_lat = bool(LATIN_RE.search(s))
    if has_eth and has_lat:
        return "Mixed (Amharic + Latin)"
    if has_eth:
        return "Pure Amharic (Ethiopic)"
    return "English / Other"


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    print("Dataset shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nDuplicate normalized comments:")
    print(df["normalized_comment"].duplicated().sum())

    print("\nUnique EBC videos:", df["video_id"].nunique())
    print("\nTop videos by comment count:")
    print(df["video_id"].value_counts().head(10))

    df["comment_length"] = df["normalized_comment"].astype(str).str.len()
    print("\nComment length summary:")
    print(df["comment_length"].describe())

    df["language_type"] = df["normalized_comment"].apply(classify_language)
    print("\nLanguage distribution:")
    print(df["language_type"].value_counts())

    os.makedirs(PLOT_DIR, exist_ok=True)
    ax = df["label"].value_counts().plot(
        kind="bar",
        color=["#2e7d32", "#c62828"],
        title="Hate Speech Class Distribution (EBC Amharic Comments)",
    )
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Comments")
    plt.xticks(rotation=0)
    plt.tight_layout()
    chart_path = os.path.join(PLOT_DIR, "class_distribution.png")
    plt.savefig(chart_path, dpi=150)
    print(f"\nSaved class distribution chart to: {chart_path}")
    plt.show()


if __name__ == "__main__":
    main()
