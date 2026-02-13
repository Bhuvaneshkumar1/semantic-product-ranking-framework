import pandas as pd
import os

TRAIN_PATH = "../data/training/training_reviews.csv"
OUTPUT_PATH = "../data/training/top2vec_documents.csv"

df = pd.read_csv(TRAIN_PATH)
df["review_text"] = df["review_text"].astype(str)

# Remove very short reviews
df = df[df["review_text"].str.len() > 20]

# Keep only document column
docs = df[["review_text"]].copy()

docs.to_csv(OUTPUT_PATH, index=False)

print("Prepared documents for Top2Vec.")
print("Total documents:", len(docs))
print("Saved to:", OUTPUT_PATH)
