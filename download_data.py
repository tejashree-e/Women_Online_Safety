from datasets import load_dataset
import pandas as pd
import os


dataset = load_dataset("tdavidson/hate_speech_offensive")
df = pd.DataFrame(dataset["train"])
df["platform"] = "Twitter"
df.to_csv("data/raw/davidson_twitter.csv", index=False)
print(df["class"].value_counts())
# 0 = hate speech, 1 = offensive, 2 = neither