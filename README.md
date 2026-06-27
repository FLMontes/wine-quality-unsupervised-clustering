# Wine Quality Segmentation — Unsupervised Learning

Portfolio project focused on unsupervised Machine Learning using the **UCI Wine Quality dataset**.

The project applies clustering and dimensionality reduction techniques to discover natural groups in wine data without using labels during model training.

The goal is to show how unsupervised learning can reveal structure, detect outliers and support exploratory analysis when target labels are not available.

---

## Why this project matters

This project demonstrates practical skills expected from a junior Data Scientist / Machine Learning profile:

- Exploratory Data Analysis with real tabular data.
- Feature scaling for distance-based algorithms.
- Clustering with KMeans and DBSCAN.
- Cluster evaluation with internal metrics.
- Dimensionality reduction with PCA, t-SNE and UMAP.
- Visual interpretation of clusters and outliers.
- Post-hoc validation using labels that were not used during training.

---

## Dataset

The project uses the public **Wine Quality dataset** from the UCI Machine Learning Repository.

| Dataset | Samples | Description |
|---|---:|---|
| Red wine | 1,599 | Physicochemical properties of red wines |
| White wine | 4,898 | Physicochemical properties of white wines |
| Combined | 6,497 | Full dataset used for unsupervised learning |

The labels `wine_type` and `quality` are kept only for later interpretation. They are not used as input variables for clustering.

---

## Methods used

### Clustering

- **KMeans** with `K=2`, selected using the elbow method.
- **DBSCAN** for density-based clustering and outlier detection.

### Dimensionality reduction

- **PCA**: fast linear projection and first visual exploration.
- **t-SNE**: non-linear projection focused on local neighborhoods.
- **UMAP**: non-linear projection with a better balance between local and global structure.

---

## Main results

| Method | Result |
|---|---|
| KMeans | 2 main clusters detected |
| KMeans Silhouette Score | ~0.28 |
| DBSCAN | Useful for outlier exploration |
| Best visualization | UMAP |

**Interpretation:** the strongest natural structure in the dataset is the separation between red and white wines. Wine quality does not appear as the main clustering axis, which suggests that quality is a more subtle and subjective variable.

---

## Repository structure

```text
wine-quality-unsupervised-clustering/
├── notebooks/
│   └── 01_wine_quality_unsupervised_clustering.ipynb
├── src/
│   ├── data_loader.py
│   └── cluster_analysis.py
├── docs/
│   ├── project_summary.md
│   └── presentation_unsupervised_learning.pptx
├── data/
│   └── README.md
├── reports/
│   └── figures/
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## How to run

Clone the repository:

```bash
git clone https://github.com/FLMontes/wine-quality-unsupervised-clustering.git
cd wine-quality-unsupervised-clustering
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the simplified clustering pipeline:

```bash
python src/cluster_analysis.py
```

Or open the full notebook:

```bash
jupyter notebook notebooks/01_wine_quality_unsupervised_clustering.ipynb
```

---

## Main takeaways

- KMeans recovered the red/white wine separation without using labels.
- DBSCAN is useful as a complementary method for detecting atypical wine profiles.
- PCA is fast and interpretable, while t-SNE and UMAP improve visual cluster separation.
- UMAP was the strongest visualization technique for this dataset.
- The project shows practical unsupervised learning, model comparison and visual exploratory analysis.

---

## Author

**Franco Leonel Montes**  
Computer Engineering student — Universidad Nacional de Córdoba  
Data Science & Machine Learning diploma graduate

- GitHub: [FLMontes](https://github.com/FLMontes)
- LinkedIn: [franco-leonel-montes](https://www.linkedin.com/in/franco-leonel-montes/)
