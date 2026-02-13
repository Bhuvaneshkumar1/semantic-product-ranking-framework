import pandas as pd
import os

RAW_PATH = "../data/raw/20191226-reviews_final_brand_corrected.csv"
OUTPUT_PATH = "../data/raw/cleaned_reviews.csv"

df = pd.read_csv(RAW_PATH)

# Ensure body is string
df["body"] = df["body"].astype(str)

# Split only at first colon
split_data = df["body"].str.split(":", n=1, expand=True)

df["phone_model"] = split_data[0].str.strip()

# If review part exists use it, else empty
df["clean_review"] = split_data[1].str.strip()

# Remove rows where no colon found (invalid structure)
df = df[df["clean_review"].notna()]

# Remove extremely short reviews
df = df[df["clean_review"].str.len() > 10]

# Keep required columns only
df = df[
    [
        "asin",
        "phone_model",
        "brand",
        "rating",
        "clean_review"
    ]
]

df = df.rename(columns={"clean_review": "review_text"})

os.makedirs("../data/raw", exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("Cleaning completed.")
print("Total cleaned rows:", len(df))
print("Saved to:", OUTPUT_PATH)
