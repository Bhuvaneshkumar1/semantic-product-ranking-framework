import pandas as pd

TOPSIS_PATH = "../outputs/final_ranked_phones.csv"
RAW_PATH = "../data/raw/reviews_with_topics.csv"

# ---------------------------------------
# Load Data
# ---------------------------------------
topsis_df = pd.read_csv(TOPSIS_PATH)
raw_df = pd.read_csv(RAW_PATH)

# ---------------------------------------
# Baseline: Rating-only ranking
# ---------------------------------------
baseline = raw_df.groupby("phone_model").agg(
    avg_rating=("rating", "mean"),
    total_reviews=("rating", "count")
).reset_index()

baseline = baseline.sort_values(
    ["avg_rating", "total_reviews"],
    ascending=False
).reset_index(drop=True)

baseline["baseline_rank"] = range(1, len(baseline) + 1)

# ---------------------------------------
# Merge with TOPSIS
# ---------------------------------------
comparison = topsis_df.merge(
    baseline[["phone_model", "baseline_rank"]],
    on="phone_model"
)

# ---------------------------------------
# Rank Difference
# ---------------------------------------
comparison["rank_difference"] = (
    comparison["baseline_rank"] - comparison["rank"]
)

# ---------------------------------------
# Correlation Between Rankings
# ---------------------------------------
rank_corr = comparison[["baseline_rank", "rank"]].corr()

print("Ranking Correlation Matrix:")
print(rank_corr)

# ---------------------------------------
# Overlap in Top 20
# ---------------------------------------
top20_topsis = set(comparison.head(20)["phone_model"])
top20_baseline = set(
    baseline.head(20)["phone_model"]
)

overlap = len(top20_topsis.intersection(top20_baseline))

print("\nTop 20 Overlap:", overlap, "/ 20")

# ---------------------------------------
# Phones With Largest Rank Shift
# ---------------------------------------
largest_shift = comparison.sort_values(
    "rank_difference",
    key=abs,
    ascending=False
).head(10)

print("\nLargest Rank Shifts:")
print(largest_shift[[
    "phone_model",
    "rank",
    "baseline_rank",
    "rank_difference"
]])

print("\nEvaluation Complete.")
