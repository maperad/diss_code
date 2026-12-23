from pathlib import Path
import numpy as np
from sklearn import metrics
import yaml
import pandas as pd
from datetime import datetime
import copy
import matplotlib.pyplot as plt

from utils import flatten_dict


def set_size(width, fraction=1):
    """
    https://jwalton.info/Embed-Publication-Matplotlib-Latex/
    Set figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    width: float
            Document textwidth or columnwidth in pts
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy

    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    # Width of figure (in pts)
    fig_width_pt = width * fraction

    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5**.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio

    fig_dim = [fig_width_in, fig_height_in]

    return fig_dim


def set_plot_style(ds='CWRU'):
    # Set plot style
    plt.style.use('tableau-colorblind10')
    text_width = 384
    fig_dim = set_size(text_width)
    # fig_dim[1] *= 1.3

    colors = [
        '#003a7d',
        '#ff73b6',
        '#4ecb8d',
        '#ff9d3a',
        '#008dff',
        '#d83034',
        '#c701ff',
        '#f9e858',
        '#595959',
        '#d4d4d4'
    ]
    if ds == 'CWRU':
        target_y_map_pub_map = {
            '021IR': 'IR21',
            '007IR': 'IR07',
            '014IR': 'IR14',
            '014OR': 'OR14',
            '007OR': 'OR07',
            '021OR': 'OR21',
            '014B': 'B14',
            '007B': 'B07',
            '021B': 'B21',
            'Normal': 'noFault'
        }
    else:
        target_y_map_pub_map = {}

    label_size = 10

    tex_fonts = {
        # Use LaTeX to write all text
        "text.usetex": True,
        "font.family": "serif",
        # Use 10pt font in plots, to match 10pt font in document
        "axes.labelsize": label_size,  # 8,
        "font.size": label_size,  # 8,
        # Make the legend/label fonts a little smaller
        "legend.fontsize": label_size-2,  # 6,
        "xtick.labelsize": label_size-2,  # 6,
        "ytick.labelsize": label_size-2,  # 6
    }
    # Latex needs to be installed on the system
    plt.rcParams.update(tex_fonts)
    return fig_dim, colors, target_y_map_pub_map


def single_experiment_run(
        conf, run, n_runs, dataset, main_func, save_models, verbose=False
):
    time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if verbose:
        print(
            f"----- Experiment {run}/{n_runs} "
            f"----- {time} -----"
        )
    conf_in = copy.deepcopy(conf)
    model = conf_in['model']['type']
    model_m = f"{model}: {list(conf_in['model'][model].items())}"
    msg = (
        f"Random state: {conf_in['seed']} "
        f"| {model_m} "
        f"| Train settings: {conf_in['data'][dataset]['train_settings']} "
        f"| OOD faults: "
        f"{conf_in['data'][dataset]['load']['ood_faults']}"
        f"| Losses: clf: {list(conf_in['loss']['clf']['losses'].keys())} "
    )
    try:
        m = conf_in['loss']['embedding']['losses']['Emb-KG']
        m = list(m.items())
        msg += (
            f"emb: {m}"
        )
    except KeyError:
        pass
    if verbose:
        print(msg)
    main_func(conf_in, save_models)


def mean_reciprocal_rank(y_true, y_score):
    """
    Vectorized calculation of Mean Reciprocal Rank (MRR) given true labels and
    scores, where higher scores are better matches.

    Parameters:
    - y_true (1D array-like): Array of true class labels, one per instance.
    - y_score (2D array-like): 2D array where each row contains scores for
        each class for a given instance (higher scores mean better matches).

    Returns:
    - float: Mean Reciprocal Rank (MRR) score.
    """
    # Convert inputs to NumPy arrays for vectorized operations
    y_true = np.array(y_true)
    y_score = np.array(y_score)

    # Get the indices of classes sorted by score in descending order
    # (higher scores first)
    ranked_classes = np.argsort(y_score, axis=1)[:, ::-1]

    # Find the rank position of the true label for each instance
    # This gives a 2D array where `ranked_classes == y_true[:, np.newaxis]`
    # marks positions of true labels with `True`
    true_ranks = (ranked_classes == y_true[:, np.newaxis]).argmax(axis=1) + 1

    # Calculate reciprocal rank for each instance
    reciprocal_ranks = 1 / true_ranks

    # Calculate and return the mean of the reciprocal ranks
    mrr = np.mean(reciprocal_ranks)
    return mrr


def get_cluster_mean_invcov(emb_x, emb_y):
    clust_centroids = []
    clust_inv_covs = []
    for y_j in sorted(set(emb_y)):
        mask_y_j = emb_y == y_j
        cen_y_j = emb_x[mask_y_j].mean(axis=0)
        clust_centroids.append(cen_y_j)
        if sum(mask_y_j) == 1:
            # Set cov to ID matrix if only one instance in cluster
            # This reduces Mahalanobis distance to Euclidean distance
            inv_cov_y_j = np.eye(emb_x.shape[1])
        else:
            cov_y_j = np.cov(emb_x[mask_y_j].T)
            inv_cov_y_j = np.linalg.pinv(cov_y_j)
        clust_inv_covs.append(inv_cov_y_j)
    clust_centroids = np.array(clust_centroids)
    clust_inv_covs = np.array(clust_inv_covs)
    return clust_centroids, clust_inv_covs


def get_mah_dist_from_emb(
        emb_x: np.array, clust_centroids: np.array, clust_inv_covs: np.array
) -> np.array:
    mah_dist = np.zeros((emb_x.shape[0], clust_centroids.shape[0]))
    for i, cen in enumerate(clust_centroids):
        mah_dist[:, i] = metrics.pairwise_distances(
            emb_x, cen.reshape(1, -1), metric='mahalanobis',
            VI=clust_inv_covs[i]
        ).reshape(-1)
    return mah_dist


def binary_clf_metrics_min_dist(dist_min, y_true, thr):
    y_pred = dist_min > thr
    res = {}
    res['acc'] = metrics.accuracy_score(y_true, y_pred)
    res['recall'] = metrics.recall_score(y_true, y_pred, zero_division=0)
    res['precision'] = metrics.precision_score(y_true, y_pred, zero_division=0)
    res['f1'] = metrics.f1_score(y_true, y_pred, zero_division=0)
    res = {k: round(float(v), 4) for k, v in res.items()}
    return res


def binary_clf_metrics_dist(dist_all, y_true, thr_dict):
    clf_pred = dist_all.argmin(axis=1)
    dist_min = dist_all.min(axis=1)
    dist_thr = np.array([
        float(thr_dict[k]) if k in thr_dict.keys() else 0
        for k in clf_pred
    ])
    y_pred = dist_min > dist_thr
    res = {}
    res['acc'] = metrics.accuracy_score(y_true, y_pred)
    res['recall'] = metrics.recall_score(y_true, y_pred, zero_division=0)
    res['precision'] = metrics.precision_score(y_true, y_pred, zero_division=0)
    res['f1'] = metrics.f1_score(y_true, y_pred, zero_division=0)
    res = {k: round(float(v), 4) for k, v in res.items()}
    return res


def calc_clf_metrics(
        y_true, y_score,
        y_target_map=None, y_hierarchy_dict=None,
        acc_only=False
):
    # Classification evaluation
    # https://scikit-learn.org/stable/modules/model_evaluation.html
    metrics_res = {}
    # Accuracy
    metrics_res['acc'] = metrics.accuracy_score(y_true, y_score.argmax(axis=1))
    if acc_only:
        return metrics_res
    # Mean reciprocal rank
    metrics_res['mrr'] = mean_reciprocal_rank(y_true, y_score)
    # Accuracy based on hierarchy
    if (y_hierarchy_dict is not None) and (y_target_map is not None):
        int_to_label = {v: k for k, v in y_target_map.items()}
        for k, v in y_hierarchy_dict.items():
            y_true_h = [v[int_to_label[y_i]] for y_i in y_true]
            y_score_h = [
                v[int_to_label[y_i]] for y_i in y_score.argmax(axis=1)
            ]
            metrics_res[f'acc_{k}'] = metrics.accuracy_score(
                y_true_h, y_score_h
            )
    metrics_res = {k: round(float(v), 4) for k, v in metrics_res.items()}
    return metrics_res


def calc_cluster_metrics(x, cluster_labels, y):
    # Cluster evaluation
    metrics_res = {}
    if len(set(cluster_labels)) == 1:
        metrics_res['silhouette'] = 0
        metrics_res['calinski_harabasz'] = 0
        metrics_res['davies_bouldin'] = 0
        metrics_res['mutual_info'] = 0
        metrics_res['rand'] = 0
        metrics_res['homogeneity'] = 0
        metrics_res['completeness'] = 0
        metrics_res['v_measure'] = 0
        return metrics_res
    metrics_res['silhouette'] = metrics.silhouette_score(x, cluster_labels)
    metrics_res['calinski_harabasz'] = metrics.calinski_harabasz_score(
        x, cluster_labels
    )
    metrics_res['davies_bouldin'] = metrics.davies_bouldin_score(
        x, cluster_labels
    )
    metrics_res['mutual_info'] = metrics.mutual_info_score(
        y, cluster_labels
    )
    metrics_res['rand'] = metrics.rand_score(y, cluster_labels)
    metrics_res['homogeneity'] = metrics.homogeneity_score(
        y, cluster_labels
    )
    metrics_res['completeness'] = metrics.completeness_score(
        y, cluster_labels
    )
    metrics_res['v_measure'] = metrics.v_measure_score(y, cluster_labels)
    metrics_res = {k: round(float(v), 4) for k, v in metrics_res.items()}
    return metrics_res


def summarize_experiments(experiment_path: Path, save: bool = True) -> None:
    # Get all config and metric paths of experiment
    config_paths = list(experiment_path.glob("*/config.yaml"))
    metrics_paths = list(experiment_path.glob("*/metrics.yaml"))

    # Load config and metric files
    config_files = {}
    metric_files = {}
    i = 0
    for path in config_paths:
        with open(path) as file:
            config_files[i] = yaml.load(file, Loader=yaml.FullLoader)
        i += 1
    i = 0
    for path in metrics_paths:
        with open(path) as file:
            metric_files[i] = yaml.load(file, Loader=yaml.FullLoader)
        i += 1

    # Save all configs and metrics in one dataframe
    datasets = ['CWRU', 'PHM22Rockdrill', 'PHMAP23Spacecraftpropulsion']
    df_out = pd.DataFrame()
    for i, config in config_files.items():
        metric = metric_files[i]

        # Delete irrelevant dataset inforamtion
        rel_dataset = config['dataset']
        for k_data in list(config['data'].keys()):
            if (k_data in datasets) and (k_data != rel_dataset):
                config['data'].pop(k_data)

        config = flatten_dict(config)
        config_cols = list(config.keys())
        config_values = [str(v) for v in config.values()]
        metric_cols = list(metric.keys())
        metric_values = list(metric.values())
        df_config = pd.DataFrame([config_values], columns=config_cols)
        df_metric = pd.DataFrame([metric_values], columns=metric_cols)
        df_i = pd.concat([df_config, df_metric], axis=1)
        df_out = pd.concat([df_out, df_i], axis=0)
    df_out.drop('model_summary', axis=1, inplace=True)
    df_out.drop('seed', axis=1, inplace=True)
    metric_cols = [
        col for col in df_out.columns
        if (
            (('loss' in col) or ('clf' in col)
             or ('kg_cent' in col) or ('acc' in col)
             or ('recall' in col) or ('precision' in col)
             or ('f1' in col) or ('mrr' in col)
             or ('_dist_' in col))
            and (not col.startswith('loss_'))
        )
    ]
    config_cols = [col for col in df_out.columns if col not in metric_cols]

    # Delete columns that are not relevant for all metrics
    metric_cols = [
        col
        for col in metric_cols
        if col not in ['emb_dist_thr_class', 'proj_dist_thr_class']
    ]

    # Define aggregation function
    def agg_func(x):
        agg_dict = {
            f"{k}_mean": round(x[k].mean(), 2) for k in metric_cols
        }
        agg_dict |= {
            f"{k}_std": round(x[k].std(), 2) for k in metric_cols
        }
        agg_dict = dict(sorted(agg_dict.items()))
        return pd.Series(agg_dict, index=list(agg_dict.keys()))

    # Group all metrics by all config columns
    df_grouped = df_out.groupby(config_cols, dropna=False).apply(
        agg_func
    ).reset_index()

    df_grouped['count'] = df_out.groupby(
        config_cols, dropna=False
    ).size().values

    df_grouped['n_tr_settings'] = df_grouped[
        f"data_{rel_dataset}_train_settings"
    ].apply(lambda x: len(x.split(', ')))

    # Define relevant config columns
    rel_config_cols = [
        'dataset',
        f"data_{rel_dataset}_kg_path",
        'data_batch_size',
        'data_train_size',
        'model_type',
        'model_GNN_cnn_pre',
        'model_GNN_graph_graph_type',
        'model_GNN_graph_split_type',
        'loss_embedding_epochs',
        'loss_embedding_losses_Emb-KG_params_name',
        'loss_embedding_losses_Emb-KG_use_emb',
        f"data_{rel_dataset}_train_settings",
        f"data_{rel_dataset}_load_ood_faults",
    ]

    # Pure classfication results (setting transfer)
    df_clf = df_grouped.loc[
        df_grouped[f"data_{rel_dataset}_load_ood_faults"] == '[]',
        rel_config_cols + [
            'n_tr_settings',
            'count',
            'clf_train_setting_acc_mean',
            'clf_train_setting_acc_std',
            'clf_train_setting_acc_fault_pos_mean',
            'clf_train_setting_acc_fault_pos_std',
            'clf_train_setting_acc_fault_mean',
            'clf_train_setting_acc_fault_std',
            'clf_train_setting_mrr_mean',
            'clf_train_setting_mrr_std',
            'clf_test_setting_acc_mean',
            'clf_test_setting_acc_std',
            'clf_test_setting_acc_fault_pos_mean',
            'clf_test_setting_acc_fault_pos_std',
            'clf_test_setting_acc_fault_mean',
            'clf_test_setting_acc_fault_std',
            'clf_test_setting_mrr_mean',
            'clf_test_setting_mrr_std'
        ]
    ]
    df_clf.drop(f"data_{rel_dataset}_load_ood_faults", axis=1, inplace=True)

    try:
        # Compare emb dist ood against lin(proj) ood clf
        df_ood = df_grouped.loc[
            df_grouped[f"data_{rel_dataset}_load_ood_faults"] != '[]',
            rel_config_cols + [
                'n_tr_settings',
                'count',
                'emb_dist_thr_all_mean',
                'emb_dist_thr_all_std',
                'ood_all_acc_emb_class_mean',
                'ood_all_acc_emb_class_std',
                'ood_all_acc_emb_one_mean',
                'ood_all_acc_emb_one_std',
                'ood_all_f1_emb_class_mean',
                'ood_all_f1_emb_class_std',
                'ood_all_f1_emb_one_mean',
                'ood_all_f1_emb_one_std',
                'ood_all_precision_emb_class_mean',
                'ood_all_precision_emb_class_std',
                'ood_all_precision_emb_one_mean',
                'ood_all_precision_emb_one_std',
                'ood_all_recall_emb_class_mean',
                'ood_all_recall_emb_class_std',
                'ood_all_recall_emb_one_mean',
                'ood_all_recall_emb_one_std',
                'ood_train_setting_acc_emb_class_mean',
                'ood_train_setting_acc_emb_class_std',
                'ood_train_setting_acc_emb_one_mean',
                'ood_train_setting_acc_emb_one_std',
                'ood_train_setting_ood_acc_emb_class_mean',
                'ood_train_setting_ood_acc_emb_class_std',
                'ood_train_setting_ood_acc_emb_one_mean',
                'ood_train_setting_ood_acc_emb_one_std',
                'ood_train_setting_ood_recall_emb_class_mean',
                'ood_train_setting_ood_recall_emb_class_std',
                'ood_train_setting_ood_recall_emb_one_mean',
                'ood_train_setting_ood_recall_emb_one_std',
                'ood_test_setting_acc_emb_class_mean',
                'ood_test_setting_acc_emb_class_std',
                'ood_test_setting_acc_emb_one_mean',
                'ood_test_setting_acc_emb_one_std',
                'ood_test_setting_ood_acc_emb_class_mean',
                'ood_test_setting_ood_acc_emb_class_std',
                'ood_test_setting_ood_acc_emb_one_mean',
                'ood_test_setting_ood_acc_emb_one_std',
                'ood_test_setting_ood_recall_emb_class_mean',
                'ood_test_setting_ood_recall_emb_class_std',
                'ood_test_setting_ood_recall_emb_one_mean',
                'ood_test_setting_ood_recall_emb_one_std',
            ]
        ]
    except KeyError:
        df_ood = pd.DataFrame()

    if save:
        # Save results to one excel file with multiple sheets
        res_path = Path(experiment_path / "00_results")
        res_path.mkdir(exist_ok=True)
        with pd.ExcelWriter(res_path / 'results.xlsx') as writer:
            df_out.to_excel(writer, sheet_name='All', index=False)
            df_grouped.to_excel(writer, sheet_name='AllGrouped', index=False)
            df_clf.to_excel(writer, sheet_name='CLF', index=False)
            df_ood.to_excel(writer, sheet_name='OOD', index=False)
    else:
        return df_grouped, df_clf, df_ood
