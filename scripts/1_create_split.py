import pandas as pd
import os
from sklearn.model_selection import train_test_split

RAW_PATH = "../data/raw/cleaned_reviews.csv"

df = pd.read_csv(RAW_PATH)
df["review_text"] = df["review_text"].astype(str)

# Split by phone_model (no leakage)
unique_models = df["phone_model"].unique()

train_models, rank_models = train_test_split(
    unique_models,
    test_size=0.7,
    random_state=42
)

train_df = df[df["phone_model"].isin(train_models)]
rank_df = df[df["phone_model"].isin(rank_models)]

os.makedirs("../data/training", exist_ok=True)
os.makedirs("../data/ranking", exist_ok=True)

train_df.to_csv("../data/training/training_reviews.csv", index=False)
rank_df.to_csv("../data/ranking/ranking_reviews.csv", index=False)

print("Split completed.")
print("Training models:", len(train_models))
print("Ranking models:", len(rank_models))
print("Training reviews:", len(train_df))
print("Ranking reviews:", len(rank_df))