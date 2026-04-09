import pandas as pd
import numpy as np
import re
import nltk
from tqdm import tqdm


nltk.download("stopwords")
nltk.download("punkt")


def clean_text(text):
    """Basic text cleaning."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"@\w+", "", text)  # remove @mentions
    text = re.sub(r"#(\w+)", r"\1", text)  # remove # from hashtags
    text = re.sub(r"[^\w\s.,!?'\-]", "", text)  # keep basic punctuation
    text = re.sub(r"\s+", " ", text).strip()

    return text


def load_edos():
    """Load and standardize EDOS dataset."""
    df = pd.read_csv("data/raw/edos_labelled_aggregated.csv")

    df = df.rename(columns={
        "text": "comment_text",
        "label_sexist": "is_harmful"
    })

    df["platform"] = df.get("source", "Reddit/Gab")
    df["is_harmful"] = (df["is_harmful"] == "sexist").astype(int)
    df["severity_type"] = df.get("label_category", "unknown")
    df["comment_text"] = df["comment_text"].apply(clean_text)
    df["dataset_source"] = "EDOS"

    return df[[
        "comment_text",
        "is_harmful",
        "severity_type",
        "platform",
        "dataset_source"
    ]]


def load_ucb():
    """Load UC Berkeley dataset — primary severity scores."""
    df = pd.read_csv("data/raw/ucb_measuring_hate_speech.csv")

    df = df.rename(columns={"text": "comment_text"})

    df["is_harmful"] = (df["hate_speech_score"] > 0).astype(int)
    df["toxicity_score"] = df["hate_speech_score"]  # continuous 0-1+
    df["threat_score"] = df.get("threat", 0)
    df["comment_text"] = df["comment_text"].apply(clean_text)
    df["dataset_source"] = "UCB"

    return df[[
        "comment_text",
        "is_harmful",
        "toxicity_score",
        "threat_score",
        "platform",
        "dataset_source"
    ]]


def load_davidson():
    """Load Davidson Twitter dataset."""
    df = pd.read_csv("data/raw/davidson_twitter.csv")

    df = df.rename(columns={"tweet": "comment_text"})

    # class 0 = hate, 1 = offensive, 2 = neither
    df["is_harmful"] = (df["class"] <= 1).astype(int)
    df["toxicity_score"] = df["class"].map({0: 1.0, 1: 0.5, 2: 0.0})
    df["platform"] = "Twitter"
    df["comment_text"] = df["comment_text"].apply(clean_text)
    df["dataset_source"] = "Davidson"

    return df[[
        "comment_text",
        "is_harmful",
        "toxicity_score",
        "platform",
        "dataset_source"
    ]]


def merge_all():
    """Merge all datasets into one master DataFrame."""
    edos = load_edos()
    ucb = load_ucb()
    dav = load_davidson()

    master = pd.concat([edos, ucb, dav], ignore_index=True)

    # Fill missing numeric columns
    for col in ["toxicity_score", "threat_score"]:
        if col not in master.columns:
            master[col] = 0.0
        master[col] = master[col].fillna(0.0)

    master.to_csv("data/processed/master_dataset.csv", index=False)

    print(f"Master dataset: {len(master)} rows")
    print(master["platform"].value_counts())

    return master


if __name__ == "__main__":
    df = merge_all()
    print(df.head())