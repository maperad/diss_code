import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.cluster import OPTICS, KMeans
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from utils_eval import calc_cluster_metrics, calc_clf_metrics


def kg_centroid_clustering(
        emb_x, y, kg_emb_dict, y_target_map=None, y_hierarchy_dict=None,
        acc_only=False, dist_metric='cosine'
):
    # Evaluate cluster against kg embeddings
    y_kg = np.array(sorted(list(kg_emb_dict.keys())))
    emb_kg = np.array([kg_emb_dict[k] for k in y_kg])
    dist_to_kg = pairwise_distances(
        emb_x, emb_kg, metric=dist_metric
    )
    metrics_res = calc_clf_metrics(
        y, -dist_to_kg, y_target_map, y_hierarchy_dict, acc_only
    )
    if acc_only:
        return metrics_res
    label_dist_kg = np.argmin(dist_to_kg, axis=1)
    metrics_res |= calc_cluster_metrics(
        emb_x, label_dist_kg, y
    )
    return metrics_res


def cluster_embedding(emb_x, y, algo='kmeans'):
    n_classes = len(set(y))
    if algo == 'optics':
        cluster = OPTICS(n_jobs=-1).fit(emb_x)
        n_clusters = len(set(cluster.labels_))
    elif algo == 'kmeans':
        range_n_clusters = [
            n_classes, n_classes+1, n_classes+2
        ]
        silhouette_avg = -2
        for n_cl in range_n_clusters:
            cluster_n = KMeans(n_clusters=n_cl).fit(emb_x)
            if silhouette_avg < silhouette_score(
                    emb_x, cluster_n.labels_
            ):
                silhouette_avg = silhouette_score(
                    emb_x, cluster_n.labels_
                )
                cluster = cluster_n
                n_clusters = n_cl
    else:
        raise NotImplementedError(
            f'Clustering algorithm {algo} not implemented.'
        )
    metrics_res = calc_cluster_metrics(
        emb_x, cluster.labels_, y
    )
    metrics_res['n_clusters'] = n_clusters
    metrics_res['cluster_class_diff'] = n_clusters - n_classes
    return metrics_res


def visualize_embedding(
        emb_x_dict, y_dict, label_to_name, algo='tsne',
        save_path=None, kg_emb_dict=None
):
    n_dl = len(emb_x_dict)
    _, ax = plt.subplots(ncols=n_dl, figsize=(5*n_dl, 5))
    for dl_i, k in enumerate(emb_x_dict.keys()):
        emb_x, y = emb_x_dict[k], y_dict[k]
        if kg_emb_dict is not None:
            emb_kg = np.array(list(kg_emb_dict.values()))
            y_kg = np.array(list(kg_emb_dict.keys()))
            emb_x = np.concatenate([emb_x, emb_kg], axis=0)
            y = np.concatenate([y, y_kg], axis=0)
        if algo == 'tsne':
            try:
                emb_x_2d = TSNE(n_components=2, n_jobs=-1).fit_transform(emb_x)
                k += ' (t-SNE)'
            except ValueError:
                emb_x_2d = PCA(n_components=2).fit_transform(emb_x)
                k += ' (PCA)'
        elif algo == 'pca':
            emb_x_2d = PCA(n_components=2).fit_transform(emb_x)
            k += ' (PCA)'
        else:
            raise NotImplementedError(
                f'Algorithm {algo} not implemented.'
                f' Choose from [tsne, pca].'
            )
        for lab in sorted(set(y)):
            ax[dl_i].scatter(
                emb_x_2d[y == lab, 0], emb_x_2d[y == lab, 1],
                label=label_to_name[lab], alpha=0.5, s=10
            )
        if kg_emb_dict is not None:
            kg_emb_2d = emb_x_2d[-len(y_kg):]
            for emb_i, emb_lab in enumerate(y_kg):
                ax[dl_i].annotate(
                    label_to_name[emb_lab],
                    (kg_emb_2d[emb_i, 0], kg_emb_2d[emb_i, 1])
                )
        ax[dl_i].set_title(k)
    ax[dl_i].legend()
    if save_path is not None:
        plt.savefig(save_path)
    else:
        plt.show()
