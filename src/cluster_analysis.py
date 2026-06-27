from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))
from data_loader import load_wine_quality


def prepare_features(df: pd.DataFrame):
    X = df.drop(columns=["wine_type", "quality"])
    return StandardScaler().fit_transform(X)


def run_kmeans(X_scaled) -> None:
    model = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    print("KMeans — K=2")
    print(f"Silhouette Score: {silhouette_score(X_scaled, labels):.3f}")
    print(f"Calinski-Harabasz Score: {calinski_harabasz_score(X_scaled, labels):.3f}")
    print(f"Davies-Bouldin Score: {davies_bouldin_score(X_scaled, labels):.3f}")


def run_dbscan(X_scaled, eps: float = 3.5, min_samples: int = 22) -> None:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X_scaled)
    clusters = sorted(set(labels) - {-1})
    noise_points = int((labels == -1).sum())
    print("\nDBSCAN")
    print(f"Clusters found: {len(clusters)}")
    print(f"Noise points: {noise_points}")
    if len(clusters) > 1:
        print(f"Silhouette Score: {silhouette_score(X_scaled, labels):.3f}")
    else:
        print("Silhouette Score: not available because fewer than 2 valid clusters were found.")


if __name__ == "__main__":
    data = load_wine_quality()
    features = prepare_features(data)
    run_kmeans(features)
    run_dbscan(features)
