import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_PATH = "../outputs/final_ranked_phones.csv"

df = pd.read_csv(DATA_PATH)

print("Total phones:", len(df))

# -----------------------------------
# 1. Correlation Analysis
# -----------------------------------
corr = df[["avg_rating", "topsis_score"]].corr()

print("\nCorrelation Matrix:")
print(corr)

# -----------------------------------
# 2. Basic Statistics
# -----------------------------------
print("\nScore Statistics:")
print(df["topsis_score"].describe())

# -----------------------------------
# 3. Top 10 vs Bottom 10 Comparison
# -----------------------------------
print("\nTop 10 Phones:")
print(df[["phone_model", "avg_rating",
          "total_reviews", "topsis_score"]].head(10))

print("\nBottom 10 Phones:")
print(df[["phone_model", "avg_rating",
          "total_reviews", "topsis_score"]].tail(10))

# -----------------------------------
# 4. Distribution Plot
# -----------------------------------
plt.hist(df["topsis_score"], bins=30)
plt.title("TOPSIS Score Distribution")
plt.xlabel("TOPSIS Score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("../outputs/topsis_distribution.png")
plt.close()

print("\nDistribution plot saved: topsis_distribution.png")
