import pandas as pd
import numpy as np
import os

DATA_PATH = "../data/raw/reviews_with_topics.csv"

df = pd.read_csv(DATA_PATH)

print("Total reviews loaded:", len(df))

# --------------------------------------
# STEP 1 — Topic Distribution Per Phone
# --------------------------------------
topic_dist = df.groupby(["phone_model", "topic_id"]).size().reset_index(name="count")

pivot = topic_dist.pivot(
    index="phone_model",
    columns="topic_id",
    values="count"
).fillna(0)

pivot.reset_index(inplace=True)

# Normalize topic distribution per phone
topic_cols = [c for c in pivot.columns if c != "phone_model"]

pivot[topic_cols] = pivot[topic_cols].div(
    pivot[topic_cols].sum(axis=1), axis=0
)

# --------------------------------------
# STEP 2 — Add Rating & Volume
# --------------------------------------
meta = df.groupby("phone_model").agg(
    avg_rating=("rating", "mean"),
    total_reviews=("rating", "count")
).reset_index()

final = pivot.merge(meta, on="phone_model")

# --------------------------------------
# STEP 3 — Stronger Topic Signal
# --------------------------------------

# Topic entropy (information spread)
proportions = final[topic_cols] + 1e-9
entropy = -np.sum(proportions * np.log(proportions), axis=1)

final["topic_entropy"] = entropy

criteria = final[["topic_entropy", "avg_rating", "total_reviews"]].copy()

criteria["total_reviews"] = np.log1p(criteria["total_reviews"])

# Normalize
criteria = (criteria - criteria.mean()) / (criteria.std() + 1e-9)

# Balanced weights
weights = np.array([0.4, 0.4, 0.2])

weighted = criteria * weights

# --------------------------------------
# STEP 4 — TOPSIS
# --------------------------------------
ideal_best = weighted.max()
ideal_worst = weighted.min()

d_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
d_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

final["topsis_score"] = d_worst / (d_best + d_worst)
final["topsis_score"] = final["topsis_score"].clip(0.0001, 0.9999)

# --------------------------------------
# STEP 5 — Ranking
# --------------------------------------
final = final.sort_values("topsis_score", ascending=False).reset_index(drop=True)
final["rank"] = range(1, len(final) + 1)

os.makedirs("../outputs", exist_ok=True)
final.to_csv("../outputs/final_ranked_phones.csv", index=False)

# --------------------------------------
# Diagnostics
# --------------------------------------
print("\nRanking completed.")
print("Unique phone models:", final["phone_model"].nunique())
print("Score range:",
      final["topsis_score"].min(),
      "to",
      final["topsis_score"].max())
print("\nTop 10:")
print(final[["rank",
             "phone_model",
             "avg_rating",
             "total_reviews",
             "topsis_score"]].head(10))
