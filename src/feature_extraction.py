import pandas as pd
import numpy as np
from collections import Counter

THREAT_KEYWORDS = [
    "kill", "rape", "murder", "death threat", "i will find you",
    "die", "hurt", "assault", "attack", "shoot", "stab",
    "cut", "beat", "destroy", "burn", "hang"
]


def compute_toxicity(df_platform):
    """
    Toxicity = mean toxicity_score of harmful comments, normalized to 0-100.
    Uses UCB continuous hate_speech_score where available.
    Falls back to binary label if continuous score missing.
    """
    harmful = df_platform[df_platform["is_harmful"] == 1]

    if len(harmful) == 0:
        return 0.0

    scores = harmful["toxicity_score"].fillna(0)

    # UCB scale roughly -3 to 5; normalize to 0-100
    normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    return float(normalized.mean() * 100)


def compute_threat(df_platform):
    """
    Threat = % of harmful comments containing threat keywords,
    weighted by a threat_score if available.
    Returns value 0-100.
    """
    harmful = df_platform[df_platform["is_harmful"] == 1].copy()

    if len(harmful) == 0:
        return 0.0

    def has_threat(text):
        t = str(text).lower()
        return int(any(kw in t for kw in THREAT_KEYWORDS))

    harmful["keyword_threat"] = harmful["comment_text"].apply(has_threat)

    # Combine keyword match with threat_score column if present
    if "threat_score" in harmful.columns:
        ts = harmful["threat_score"].fillna(0)
        ts_norm = (ts - ts.min()) / (ts.max() - ts.min() + 1e-9)
        combined = 0.6 * harmful["keyword_threat"] + 0.4 * ts_norm
    else:
        combined = harmful["keyword_threat"]

    return float(combined.mean() * 100)


def compute_frequency(df_platform):
    """
    Frequency = index of how concentrated/repetitive harassment is.
    High score if same users or same phrases repeat heavily.
    Uses Herfindahl-style concentration index.
    Returns 0-100.
    """
    harmful = df_platform[df_platform["is_harmful"] == 1]

    if len(harmful) == 0:
        return 0.0

    total = len(harmful)

    if "author" in harmful.columns:
        counts = harmful["author"].value_counts()
    else:
        # Proxy: count repeated 5-gram phrases as frequency signal
        texts = harmful["comment_text"].dropna().tolist()
        ngrams = []

        for t in texts:
            words = str(t).split()
            ngrams += [" ".join(words[i:i+5]) for i in range(len(words) - 4)]

        counter = Counter(ngrams)
        counts = pd.Series(counter)

    proportions = counts / total
    hhi = float((proportions ** 2).sum())  # 0 (dispersed) to 1 (concentrated)

    return hhi * 100


def compute_normalization(df_platform):
    """
    Normalization = social endorsement of harassment.
    If engagement columns (likes, retweets) exist: mean engagement on harmful / mean total.
    If not: use ratio of harmful to total comments as proxy.
    Returns 0-100.
    """
    harmful = df_platform[df_platform["is_harmful"] == 1]

    if len(df_platform) == 0:
        return 0.0

    if "likes" in df_platform.columns:
        harm_eng = harmful["likes"].fillna(0).mean()
        total_eng = df_platform["likes"].fillna(0).mean() + 1e-9
        return min(float((harm_eng / total_eng) * 50), 100)
    else:
        # Proxy: proportion of harmful content = normalization signal
        harm_ratio = len(harmful) / len(df_platform)
        return float(harm_ratio * 100)


def extract_platform_features(master_df):
    """
    For each platform in the dataset, compute all 4 WHSI input dimensions.
    Returns a DataFrame with one row per platform.
    """
    results = []

    for platform, group in master_df.groupby("platform"):
        T = compute_toxicity(group)
        Th = compute_threat(group)
        F = compute_frequency(group)
        N = compute_normalization(group)

        results.append({
            "platform": platform,
            "toxicity": round(T, 2),
            "threat": round(Th, 2),
            "frequency": round(F, 2),
            "normalization": round(N, 2),
            "n_comments": len(group),
            "n_harmful": group["is_harmful"].sum()
        })

        print(f"{platform}: T={T:.1f} Th={Th:.1f} F={F:.1f} N={N:.1f}")

    features_df = pd.DataFrame(results)
    features_df.to_csv("data/processed/platform_features.csv", index=False)

    return features_df


if __name__ == "__main__":
    master = pd.read_csv("data/processed/master_dataset.csv")

    features = extract_platform_features(master)

    print("\nFeature matrix:")
    print(features)

