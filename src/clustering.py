import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score

def run_agglomerative(scaled_df, numeric_cols):
    data = scaled_df.values

    best_score = -1
    best_k = 2
    scores = {}

    for k in range(2, 7):
        model = AgglomerativeClustering(n_clusters=k)
        labels = model.fit_predict(data)

        try:
            s = silhouette_score(data, labels)
        except:
            s = -1

        scores[k] = s
        if s > best_score:
            best_score = s
            best_k = k

    final_model = AgglomerativeClustering(n_clusters=best_k)
    final_labels = final_model.fit_predict(data)

    means = pd.DataFrame(data=scaled_df.copy())
    means["cluster"] = final_labels
    means = means.groupby("cluster")[numeric_cols].mean()

    return final_labels, means, best_k, best_score


def run_dbscan(scaled_df, numeric_cols):
    data = scaled_df.values

    eps_candidates = [0.3, 0.4, 0.5, 0.7, 1.0]
    best_eps = None
    best_score = -10

    for eps in eps_candidates:
        db = DBSCAN(eps=eps, min_samples=5)
        labels = db.fit_predict(data)

        # Count clusters (exclude noise)
        unique = set(labels)
        n_clusters = len([x for x in unique if x != -1])

        if n_clusters <= 1:
            continue

        try:
            s = silhouette_score(data, labels)
        except:
            s = -10

        if s > best_score:
            best_score = s
            best_eps = eps

    # Final DBSCAN
    final_db = DBSCAN(eps=best_eps, min_samples=5)
    final_labels = final_db.fit_predict(data)

    df = scaled_df.copy()
    df["cluster"] = final_labels
    means = df[df["cluster"] != -1].groupby("cluster")[numeric_cols].mean()

    return final_labels, means, best_eps, best_score
