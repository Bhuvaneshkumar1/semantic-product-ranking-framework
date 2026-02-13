# Semantic Product Ranking Framework

## Transformer-Based Topic Modeling + Entropy + TOPSIS Decision Engine

---

## Overview

This project implements a structured multi-criteria ranking framework for mobile phones using large-scale online review data.

Instead of relying solely on average ratings, the system integrates:

- Semantic topic modeling (Top2Vec)
- Entropy-based thematic diversity
- Log-scaled review volume
- TOPSIS multi-criteria decision analysis

**Dataset Size**
- 63,954 reviews
- 717 unique phone models

---

## Problem Statement

Traditional ranking systems:

- Sort by average rating
- Ignore review text
- Over-rank low-review products
- Do not measure discussion richness

This framework introduces a mathematically grounded alternative that integrates semantic and quantitative signals.

---

## Methodology

### 1. Data Preprocessing

- Extracted phone model from review text
- Cleaned and normalized textual data
- Removed invalid entries
- Validated rating values

---

### 2. Semantic Topic Modeling (Top2Vec)

- Embedding model: `all-MiniLM-L6-v2`
- UMAP dimensionality reduction
- HDBSCAN clustering
- Automatic topic discovery

Each review receives a dominant `topic_id`.

---

### 3. Topic Aggregation & Entropy

For each phone:

- Topic distribution computed
- Shannon entropy calculated:

H = - Σ (p_i log p_i)

Entropy measures thematic richness and discussion diversity.

---

### 4. Multi-Criteria Matrix Construction

Each phone represented as:

- Average rating
- Log(1 + review count)
- Topic entropy

Weights used:

- Rating: 0.5
- Review volume: 0.2
- Entropy: 0.3

---

### 5. TOPSIS Ranking

Computed:

- Positive ideal solution
- Negative ideal solution
- Euclidean distances
- Closeness coefficient

Phones ranked by descending TOPSIS score.

---

## Experimental Results

- TOPSIS score range: 0.000 – 0.868
- Pearson correlation with average rating: 0.742
- Stable score distribution
- Significant divergence from rating-only baseline

---

## Repository Structure

semantic-product-ranking-framework/
│
├── data/
├── scripts/
│ ├── cleaning_data.py
│ ├── train_top2vec.py
│ ├── predict_topics.py
│ ├── rank_with_topsis.py
│ ├── evaluation.py
│ └── baseline_comparison.py
│
├── results/
├── requirements.txt
└── README.md


---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Top2Vec
- Sentence-Transformers
- UMAP
- HDBSCAN
- Matplotlib

---

## Strengths

- Fully unsupervised topic extraction
- Information-theoretic diversity metric
- Multi-criteria geometric ranking
- Modular and reproducible pipeline
- Scalable to large datasets

---

## Limitations

- Fixed weight configuration
- No aspect-level sentiment extraction
- No spam filtering
- Manual topic interpretation required

---

## Reproducibility

Install dependencies:

pip install -r requirements.txt


Run pipeline:

python cleaning_data.py
python train_top2vec.py
python predict_topics.py
python rank_with_topsis.py
python evaluation.py


---

## Author

Bhuvanesh Kumar  
Python Developer | Machine Learning & NLP