<div align="center">

# 🚀 Semantic Product Ranking Framework

### Transformer-Based Topic Modeling + Entropy + TOPSIS Decision Engine

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![NLP](https://img.shields.io/badge/NLP-Top2Vec-orange?style=for-the-badge)
![Decision-Making](https://img.shields.io/badge/MCDM-TOPSIS-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Project-Complete-success?style=for-the-badge)

</div>

---

## 📌 Overview

This project implements a **multi-criteria product ranking engine** that moves beyond traditional rating-based systems.

Instead of ranking products solely by average rating, this framework integrates:

- 🧠 Semantic topic modeling (Top2Vec)
- 📊 Entropy-based thematic diversity
- 📈 Log-scaled review volume stabilization
- 🎯 Multi-criteria decision analysis using TOPSIS

**Dataset Scale**
- 63,954 reviews  
- 717 unique phone models  

---

## ❗ Why Traditional Ranking Fails

Standard ranking systems:

- Sort by average rating
- Ignore review text semantics
- Over-rank low-review products
- Do not measure discussion richness

This framework introduces structured, mathematically grounded ranking.

---

# 🏗 System Architecture
```bash
Raw Reviews
↓
Data Cleaning
↓
Top2Vec Topic Modeling (Colab GPU)
↓
Topic Aggregation
↓
Entropy Computation
↓
Decision Matrix Construction
↓
TOPSIS Ranking
↓
Final Ranked Products
```

---

# 🧠 Methodology

## 1️⃣ Data Preprocessing

- Extracted phone model from review text
- Cleaned and normalized textual data
- Removed inconsistencies
- Validated rating values

---

## 2️⃣ Semantic Topic Modeling (Top2Vec)

- Embedding model: `all-MiniLM-L6-v2`
- UMAP dimensionality reduction
- HDBSCAN density clustering
- Automatic topic discovery (no predefined topic count)

Each review receives a dominant `topic_id`.

---

## 3️⃣ Entropy-Based Thematic Diversity

Shannon Entropy:

H = - Σ (p_i log p_i)


Measures thematic richness of product discussions.

Higher entropy → broader multi-aspect engagement.

---

## 4️⃣ Multi-Criteria Decision Matrix

Each phone represented as:

- Average rating
- Log(1 + review count)
- Topic entropy

Weights applied:

- Rating: 0.5  
- Review volume: 0.2  
- Entropy: 0.3  

---

## 5️⃣ TOPSIS Ranking

Computed:

- Positive Ideal Solution
- Negative Ideal Solution
- Euclidean distances
- Closeness coefficient

Phones ranked by descending TOPSIS score.

---

# 📊 Experimental Results

- TOPSIS Score Range: 0.000 – 0.868  
- Pearson Correlation with Rating: 0.742  
- Stable distribution  
- Significant divergence from baseline ranking  

The system produces balanced, multi-dimensional rankings.

---

# ☁️ Google Colab (Top2Vec Training)

Due to computational requirements of transformer-based embeddings, Top2Vec training was performed in Google Colab.

### Colab Runtime Configuration

- Runtime Type: GPU
- Embedding Model: all-MiniLM-L6-v2
- Training Subset: 40,000 reviews

### Colab Workflow

1. Upload cleaned dataset  
2. Install dependencies:
!pip install top2vec[sentence_encoders]
!pip install umap-learn hdbscan

3. Train Top2Vec model  
4. Extract document-level topic assignments  
5. Export `reviews_with_topics.csv`  
6. Download output file  
7. Continue aggregation and ranking locally  

---

## 🔁 Hybrid Execution Strategy

- Topic modeling → Google Colab (GPU accelerated)
- Aggregation + Ranking → Local environment
- Evaluation + Visualization → Local environment

This ensures:
- Efficient transformer embedding computation
- Lightweight local processing
- Reproducible modular pipeline

---

# 📂 Repository Structure
```bash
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
```

---

# 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- Top2Vec
- Sentence-Transformers
- UMAP
- HDBSCAN
- Matplotlib

---

# 🎯 Key Strengths

- Fully unsupervised NLP pipeline
- Information-theoretic modeling
- Geometric multi-criteria ranking
- Modular and reproducible architecture
- Scalable to large datasets

---

# ⚠ Limitations

- Fixed weight configuration
- No aspect-level sentiment extraction
- No spam detection module
- Topic labeling requires manual interpretation

---

# 🔬 Potential Applications

This framework can be adapted for:

- Vulnerability prioritization systems
- Threat intelligence clustering
- Risk scoring engines
- Decision support systems
- Large-scale review analytics

---

# ⚙️ Reproducibility

Install dependencies:
```bash
pip install -r requirements.txt
```

Run pipeline:
```bash
python cleaning_data.py
```
```bash
python train_top2vec.py
```
```bash
python predict_topics.py
```
```bash
python rank_with_topsis.py
```
```bash
python evaluation.py
```


---

<div align="center">

## 👤 Author

**Bhuvanesh Kumar**  
Python Developer | Machine Learning & NLP | Analytical Systems Engineer  

</div>
