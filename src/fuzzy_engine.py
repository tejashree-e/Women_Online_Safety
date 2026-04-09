import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless mode for saving
import matplotlib.pyplot as plt

# ── DEFINE INPUT UNIVERSE OF DISCOURSE (0-100 scale) ──
x_toxicity = np.arange(0, 101, 1)
x_threat = np.arange(0, 101, 1)
x_frequency = np.arange(0, 101, 1)
x_normalization = np.arange(0, 101, 1)
x_whsi = np.arange(0, 101, 1)

# ── MEMBERSHIP FUNCTIONS FOR EACH INPUT ──
# Toxicity
tox_low = fuzz.trimf(x_toxicity, [0, 0, 40])
tox_med = fuzz.trimf(x_toxicity, [20, 50, 80])
tox_high = fuzz.trimf(x_toxicity, [60, 100, 100])

# Threat
thr_low = fuzz.trimf(x_threat, [0, 0, 30])
thr_med = fuzz.trimf(x_threat, [15, 45, 75])
thr_high = fuzz.trimf(x_threat, [55, 100, 100])

# Frequency
frq_low = fuzz.trimf(x_frequency, [0, 0, 35])
frq_med = fuzz.trimf(x_frequency, [20, 50, 80])
frq_high = fuzz.trimf(x_frequency, [60, 100, 100])

# Normalization
nor_low = fuzz.trimf(x_normalization, [0, 0, 30])
nor_med = fuzz.trimf(x_normalization, [15, 45, 75])
nor_high = fuzz.trimf(x_normalization, [55, 100, 100])

# WHSI output
whsi_safe = fuzz.trimf(x_whsi, [0, 0, 30])
whsi_mod = fuzz.trimf(x_whsi, [20, 40, 60])
whsi_unsafe = fuzz.trimf(x_whsi, [45, 65, 85])
whsi_crit = fuzz.trimf(x_whsi, [70, 100, 100])

# ── FUZZY INFERENCE (Mamdani) ──
def compute_whsi(toxicity, threat, frequency, normalization):
    """
    Apply fuzzy rules and defuzzify to compute WHSI score.
    All inputs are 0-100 floats.
    Returns: (whsi_score float, category string)
    """
    # Fuzzify inputs
    tox_level_low = fuzz.interp_membership(x_toxicity, tox_low, toxicity)
    tox_level_med = fuzz.interp_membership(x_toxicity, tox_med, toxicity)
    tox_level_high = fuzz.interp_membership(x_toxicity, tox_high, toxicity)

    thr_level_low = fuzz.interp_membership(x_threat, thr_low, threat)
    thr_level_med = fuzz.interp_membership(x_threat, thr_med, threat)
    thr_level_high = fuzz.interp_membership(x_threat, thr_high, threat)

    frq_level_low = fuzz.interp_membership(x_frequency, frq_low, frequency)
    frq_level_high = fuzz.interp_membership(x_frequency, frq_high, frequency)

    nor_level_low = fuzz.interp_membership(x_normalization, nor_low, normalization)
    nor_level_med = fuzz.interp_membership(x_normalization, nor_med, normalization)
    nor_level_high = fuzz.interp_membership(x_normalization, nor_high, normalization)

    # ── FUZZY RULES ──
    # Rule 1: All low → SAFE
    r1 = np.fmin(np.fmin(tox_level_low, thr_level_low),
                 np.fmin(frq_level_low, nor_level_low))
    out_safe_r1 = np.fmin(r1, whsi_safe)

    # Rule 2: High toxicity + high threat → CRITICAL
    r2 = np.fmin(tox_level_high, thr_level_high)
    out_crit_r2 = np.fmin(r2, whsi_crit)

    # Rule 3: High normalization → UNSAFE (community endorsement is serious)
    r3 = nor_level_high
    out_unsafe_r3 = np.fmin(r3, whsi_unsafe)

    # Rule 4: Medium toxicity + medium threat → MODERATE
    r4 = np.fmin(tox_level_med, thr_level_med)
    out_mod_r4 = np.fmin(r4, whsi_mod)

    # Rule 5: High frequency even if low toxicity → MODERATE (systematic targeting)
    r5 = np.fmin(frq_level_high, tox_level_low)
    out_mod_r5 = np.fmin(r5, whsi_mod)

    # Rule 6: High threat alone → UNSAFE
    r6 = thr_level_high
    out_unsafe_r6 = np.fmin(r6, whsi_unsafe)

    # Rule 7: High toxicity + high normalization → CRITICAL
    r7 = np.fmin(tox_level_high, nor_level_high)
    out_crit_r7 = np.fmin(r7, whsi_crit)

    # Aggregate output fuzzy sets
    agg_safe = out_safe_r1
    agg_mod = np.fmax(out_mod_r4, out_mod_r5)
    agg_unsafe = np.fmax(out_unsafe_r3, out_unsafe_r6)
    agg_crit = np.fmax(out_crit_r2, out_crit_r7)
    agg_all = np.fmax(np.fmax(agg_safe, agg_mod),
                      np.fmax(agg_unsafe, agg_crit))

    # Defuzzify using centroid method
    try:
        whsi_score = fuzz.defuzz(x_whsi, agg_all, "centroid")
    except Exception:
        whsi_score = 50.0  # fallback

    # Categorize
    if whsi_score < 25:
        category = "Safe"
    elif whsi_score < 50:
        category = "Moderately Unsafe"
    elif whsi_score < 75:
        category = "Unsafe"
    else:
        category = "Critically Unsafe"

    return round(whsi_score, 2), category


def compute_all_whsi(features_df):
    """Apply compute_whsi to every platform in features_df."""
    records = []
    for _, row in features_df.iterrows():
        score, cat = compute_whsi(
            row["toxicity"], row["threat"],
            row["frequency"], row["normalization"]
        )
        records.append({
            "platform": row["platform"],
            "WHSI": score,
            "WHSI_category": cat
        })
        print(f"{row['platform']}: WHSI={score} ({cat})")
    return pd.DataFrame(records)


if __name__ == "__main__":
    features = pd.read_csv("data/processed/platform_features.csv")
    whsi_df = compute_all_whsi(features)
    whsi_df.to_csv("data/processed/whsi_scores.csv", index=False)
    print("\nWHSI scores saved.")