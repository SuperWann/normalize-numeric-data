import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import math

def plot_corr_heatmap(corr, save_path):
    plt.figure(figsize=(10, 8))
    plt.imshow(corr.values, interpolation="nearest", aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_pca_clusters(data, labels, save_path):
    pca = PCA(n_components=2)
    proj = pca.fit_transform(data)

    plt.figure(figsize=(7, 5))
    for lab in np.unique(labels):
        mask = labels == lab
        name = "noise" if lab == -1 else f"cluster {lab}"
        plt.scatter(proj[mask, 0], proj[mask, 1], label=name, s=20)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_radar_clusters(cluster_means, labels, save_path):
    num_vars = len(labels)
    angles = np.linspace(0, 2 * math.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(8, 6))
    ax = plt.subplot(111, polar=True)

    for cluster_id, row in cluster_means.iterrows():
        values = row.values.tolist()
        values += values[:1]
        ax.plot(angles, values, marker='o', label=f"Cluster {cluster_id}")
        ax.fill(angles, values, alpha=0.1)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    plt.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
