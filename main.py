import torch
# from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from datetime import datetime
import yaml
import logging
from tqdm import tqdm

from models.nn import NnBase
from models.gnn import GnnBase

from utils import flatten_list, ensure_reproduciblity, yaml_dump
from data.init_data_loader import init_data_loader
from data.base import create_emb_dataloader

from loss.loss_ltn.ltn_loss import ScoreAxiomLoss, ClfAxiomLoss
from loss.loss_ltn.bearing_clf_score import BearingClfScorerWithFreqs

from loss.loss_kg.kg_loss import KGLoss
from loss.loss_calc import set_weight_schedule

from utils_cluster import cluster_embedding, visualize_embedding, \
    kg_centroid_clustering
from utils_eval import calc_clf_metrics, get_cluster_mean_invcov, \
    get_mah_dist_from_emb, binary_clf_metrics_min_dist, binary_clf_metrics_dist


def main(config: dict, save_model: bool = False) -> None:

    if config['verbose']:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
    else:
        logging.basicConfig(level=logging.WARNING)

    ensure_reproduciblity(config['seed'])

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            device = torch.device(f"cuda:{config['cuda_device']}")
        else:
            device = torch.device('cuda')
    # device = torch.device('cpu')
    logging.info(f"Device: {device}")

    # Check what parts the model has
    if (
        ('clf' in config['loss'].keys())
        and ('embedding' in config['loss'].keys())
    ):
        parts = ['embedding', 'clf']
    else:
        parts = ['clf']

    # Get all loss types
    loss_list = flatten_list(
        [config['loss'][part]['losses'].keys() for part in parts]
    )

    # Load data
    data_set_name = config['dataset']
    data_config = config['data'][data_set_name]
    data = init_data_loader(
        data_set_name,
        data_config['path_to_dataset'],
        config['data']['force_reload'],
        data_config['kg_path'],
        config['seed']
    )
    data.get_euclidean_data(**data_config['load'])

    y_label_mapping = {
        k: v
        for k, v in data.y_target_map.items()
        if k not in data.ood_faults
    }

    score_axiom = False

    # Check if bearing score is needed
    calc_score = False
    if config['dataset'] in ['CWRU', 'MFPT']:
        calc_score = ('Score-Axiom' in loss_list) or \
            (data_config['add_scores_as_features'])

    if calc_score:
        # Calculate bearing score
        # Create y based on scores
        # This only works for bearing data!
        if config['dataset'] == 'CWRU':
            ball_pass_freqs = data.ball_pass_freqs[
                data_config['load']['fault_pos'][0]
            ]
        elif config['dataset'] == 'MFPT':
            ball_pass_freqs = data.ball_pass_freqs
        if (config['model']['type'] == 'GNN') and \
                (data_config['add_scores_as_features']):
            raise Warning(
                "Adding scores as features with current graphs does not"
                " make intuitive sense. Please check if this is intended."
            )
        scorer = BearingClfScorerWithFreqs(**ball_pass_freqs)
        pos_score = scorer.calc_all_scores(
            data.x[:, 0, :].squeeze(), data.rpm, data.obs_time
        )
        data.y_score = scorer.create_y_based_on_score(
            data.y_pos_map, pos_score
        )
        for k, v in pos_score.items():
            if 'Score-Axiom' in loss_list:
                setattr(data, k, v)
            if data_config['add_scores_as_features']:
                data.x = torch.cat(
                    (data.x, v[:, None, None]), dim=2
                )

    # Initialize losses and respective weight schedules
    criterion = {}
    criterion_weight = {}
    for part in parts:
        criterion[part] = {}
        criterion_weight[part] = {}

        if 'Clf-CE' in config['loss'][part]['losses'].keys():
            criterion[part]['Clf-CE'] = torch.nn.CrossEntropyLoss()

        if 'Score-Axiom' in config['loss'][part]['losses'].keys():
            if config['dataset'] not in ['CWRU', 'MFPT']:
                raise NotImplementedError(
                    "Score-Axiom loss only implemented for CWRU and MFPT"
                    " data sets"
                )
            score_axiom = True
            data.score = True
            criterion[part]['Score-Axiom'] = ScoreAxiomLoss(
                device,
                data.obs_time,
                **config['loss'][part]['losses']['Score-Axiom']['params']
            )
            criterion[part]['Score-Axiom'].init_constants_per_pos(
                y_label_mapping
            )

        if 'Clf-Axiom' in config['loss'][part]['losses'].keys():
            if config['dataset'] not in ['CWRU', 'MFPT']:
                raise NotImplementedError(
                    "Clf-Axiom loss only implemented for CWRU and MFPT"
                    " data sets"
                )
            criterion[part]['Clf-Axiom'] = ClfAxiomLoss(device)
            criterion[part]['Clf-Axiom'].init_constants_per_pos(
                y_label_mapping
            )

        if 'Emb-KG' in config['loss'][part]['losses'].keys():
            kg_loss_params = config['loss'][part]['losses']['Emb-KG']['params']
            criterion[part]['Emb-KG'] = KGLoss(
                **kg_loss_params
            )
            # Create y embedding based on knowledge graph
            data.get_kg_emb_target(
                Path(data_config['kg_path']),
                config['loss'][part]['losses']['Emb-KG']['excl_ood']
            )
            embedding_dim = data.y_kg_emb.shape[1]
            kg_emb_dict = {
                int(lab): data.y_kg_emb[data.y == lab][0].numpy()
                for lab in sorted(set(data.y))
            }
            use_emb = config['loss'][part]['losses']['Emb-KG']['use_emb']
        elif 'Emb-KG' not in loss_list:
            # No embedding needed
            embedding_dim = None
            kg_emb_dict = None
            kg_loss_params = None
            use_emb = False

        # Set weight schedules for losses
        for k, v in config['loss'][part]['losses'].items():
            weight_schedule = v['weight_schedule']['name']
            weight_schedule_params = v['weight_schedule']['params']
            if weight_schedule in [
                'first_half', 'second_half', 'quarter_up', 'quarter_down'
            ]:
                weight_schedule_params = {
                    'n_epochs': config['loss'][part]['epochs']
                }
            criterion_weight[part][k] = set_weight_schedule(
                weight_schedule, weight_schedule_params
            )

    if data_set_name == 'CWRU':
        train_settings = list(map(
            lambda rpm: data.rpm_mapping[rpm],
            data_config['train_settings']
        ))
    else:
        train_settings = data_config['train_settings']

    model_type = config['model']['type']
    model_config = config['model'][model_type]
    if model_type in ['CNN', 'CNN_LTN_Paper', 'MLP_LTN_Paper']:
        # Create euclidean dataloaders and init NN
        dataloader_train, dataloader_test = data.create_euclidean_dataloaders(
            test_size=1-config['data']['train_size'],
            batch_size=config['data']['batch_size'],
            setting=data_config['setting'],
            train_settings=train_settings,
            ood_fault_list=data_config['load']['ood_faults']
        )
        exemp_input = next(iter(dataloader_train))['x'].to(device)
        model = NnBase(
            n_classes=data.n_train_classes,
            input_dim=data.x.shape[2],
            input_channels=data.x.shape[1],
            projection_dim=config['projection_dim'],
            embedding_dim=embedding_dim,
            parts=parts,
            dataset=config['dataset'],
            use_emb=use_emb,
            domain_adap=model_config['domain_adap'],
            score_axiom=score_axiom,
            split_type=model_config['split_type'],
            y_label_mapping=y_label_mapping,
            model_type=model_type
        ).to(device)
    elif model_type == 'GNN':
        # Create graph data loaders and init GNN
        data.transform_to_graph_data(**model_config['graph'])
        dataloader_train, \
            dataloader_test = data.create_graph_dataloaders(
                test_size=1-config['data']['train_size'],
                batch_size=config['data']['batch_size'],
                setting=data_config['setting'],
                train_settings=train_settings,
                ood_fault_list=data_config['load']['ood_faults']
            )
        exemp_input = next(iter(dataloader_train)).to(device)
        model = GnnBase(
            n_classes=data.n_train_classes,
            projection_dim=config['projection_dim'],
            embedding_dim=embedding_dim,
            n_sensors=data.n_sensors,
            n_phases=data.n_phases,
            parts=parts,
            dataset=config['dataset'],
            use_emb=use_emb,
            y_label_mapping=y_label_mapping,
            cnn_pre=model_config['cnn_pre'],
            domain_adap=model_config['domain_adap'],
            graph_type=model_config['graph']['graph_type'],
            score_axiom=score_axiom
        ).to(device)

    del_k = [k for k, v in dataloader_test.items() if len(v) == 0]
    for k in del_k:
        # Datatloader is empty because all settings are used
        # for training and there are no ood faults
        dataloader_test.pop(k, None)

    # Save dataloader for later evaluation
    dataloader_train_eval = dataloader_train
    dataloader_test_eval = dataloader_test

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Set logging path
    clfloss = ''.join(list(config['loss']['clf']['losses'].keys()))
    loss_str = f"clf{clfloss}"
    try:
        embloss = ''.join(list(config['loss']['embedding']['losses'].keys()))
        loss_str += f"_emb{embloss}"
    except KeyError:
        pass
    if config['dataset'] == 'PHMAP23Spacecraftpropulsion':
        loss_str += f"_split{data_config['load']['split']}"
    log_parent_dir = Path(
        f"experiments/{config['dataset']}"
        f"/{config['experiment_name']}"
    )
    log_dir = (
        f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
        f"_ts{config['data']['train_size']}"
        f"_set{'_'.join([str(s) for s in train_settings])}"
        f"_{config['model']['type']}"
        f"_{loss_str}{kg_loss_params}"
        f"_{config['data']['batch_size']}"
    )
    log_dir = log_parent_dir / Path(log_dir)

    # Train and evaluate separate parts of network
    for i_p, part in enumerate(parts):

        if i_p == 0:
            if config['verbose']:
                logging.info("Model summary:")
                model.get_summary(exemp_input)

        if ('embedding' in parts) and (part == 'clf'):
            # Get embedding and put in dataloader
            train_proj_x, train_emb_x, \
                _, train_y = model.get_proj_emb_clf_y_from_dataloader(
                    dataloader_train, device
                )
            train_x = train_emb_x if use_emb else train_proj_x
            dataloader_train = create_emb_dataloader(
                train_x, train_y, config['data']['batch_size'],
                shuffle=True
            )
            del train_proj_x, train_emb_x, train_x, train_y
            dataloader_tmp = {}
            for k, v in dataloader_test.items():
                if len(v) > 0:
                    test_proj_x, test_emb_x, \
                        _, test_y = model.get_proj_emb_clf_y_from_dataloader(
                            v, device
                        )
                    test_x = test_emb_x if use_emb else test_proj_x
                    dataloader_tmp[k] = create_emb_dataloader(
                        test_x, test_y, config['data']['batch_size'],
                        shuffle=False
                    )
            dataloader_test = dataloader_tmp
            del dataloader_tmp, test_emb_x, test_proj_x, test_x, test_y

        # Train and evaluate model

        logging.info(f"Training part: {part}")
        if config['verbose']:
            epoch_progress = range(1, config['loss'][part]['epochs']+1)
        else:
            epoch_progress = tqdm(
                range(1, config['loss'][part]['epochs']+1),
                desc=f"Part: {part}",
                leave=False
            )

        for epoch in epoch_progress:

            # Train model
            model.train_epoch_step(
                data_loader=dataloader_train,
                optimizer=optimizer,
                criterion_dict=criterion[part],
                criterion_weight=criterion_weight[part],
                epoch=epoch,
                mode=part
            )

            if epoch % config['eval_interval'] == 0:
                # Evaluate model
                train_loss, train_acc = model.eval_epoch_step(
                    data_loader=dataloader_train,
                    criterion_dict=criterion[part],
                    criterion_weight=criterion_weight[part],
                    epoch=epoch,
                    mode=part,
                    kg_emb_dict=kg_emb_dict
                )
                test_loss, test_acc = {}, {}
                for k, v in dataloader_test.items():
                    if (len(v) > 0) and (not ('ood' in k)):
                        test_loss[k], test_acc[k] = model.eval_epoch_step(
                            data_loader=v,
                            criterion_dict=criterion[part],
                            criterion_weight=criterion_weight[part],
                            epoch=epoch,
                            mode=part,
                            kg_emb_dict=kg_emb_dict
                        )

                train_res = (
                    f"Train - Loss: {train_loss['loss_total']:.2f},"
                    f" Acc: {train_acc:.3f}"
                )
                test_res = ''
                for k, v in reversed(test_loss.items()):
                    if not ('ood' in k):
                        test_res += (
                            f" | Test {k} - Loss: {v['loss_total']:.2f},"
                            f" Acc: {test_acc[k]:.3f}"
                        )
                        # writer.add_scalar(
                        #     f"test_acc_{k}", test_acc[k], epoch
                        # )
                print_res = train_res + test_res
                if not config['verbose']:
                    epoch_progress.set_postfix_str(print_res)
                logging.info(
                    f"Epoch {epoch}/{config['loss'][part]['epochs']}"
                    f" | {print_res}"
                )

    metric_dict = {}

    # Evaluate performance
    logging.info("Evaluating performance")
    dataloaders = {'train': dataloader_train_eval} | dataloader_test_eval
    data.get_hierarchy_dict()
    embedding = True if 'embedding' in parts else False
    emb_x, emb_dist_min, proj_dist_min, clf_y, ood_y = {}, {}, {}, {}, {}
    emb_mah_dist, proj_mah_dist = {}, {}
    for dl_k, dl in dataloaders.items():
        proj_x, emb_x[dl_k], clf_x, clf_y[dl_k] = \
            model.get_proj_emb_clf_y_from_dataloader(
                dl, device, embedding=embedding
            )
        if not embedding:
            emb_x[dl_k] = proj_x
        clf_res = calc_clf_metrics(
            clf_y[dl_k], clf_x
        )
        metric_dict |= {
            f'clf_{dl_k}_{k}': v for k, v in clf_res.items()
        }

        if embedding:
            if kg_emb_dict is not None:
                acc_kg = kg_centroid_clustering(
                    emb_x[dl_k], clf_y[dl_k], kg_emb_dict, data.y_target_map,
                    data.y_hierarchy_dict, acc_only=True, dist_metric='cosine'
                )
                metric_dict |= {
                    f'kg_cent_acc_{dl_k}_{k}': v for k, v in acc_kg.items()
                }

        if dl_k == 'train':
            emb_clust_m, emb_clust_inv_cov = get_cluster_mean_invcov(
                emb_x[dl_k], clf_y[dl_k]
            )
            proj_clust_m, proj_clust_inv_cov = get_cluster_mean_invcov(
                proj_x, clf_y[dl_k]
            )

            emb_mah_dist[dl_k] = get_mah_dist_from_emb(
                emb_x[dl_k], emb_clust_m, emb_clust_inv_cov
            )
            proj_mah_dist[dl_k] = get_mah_dist_from_emb(
                proj_x, proj_clust_m, proj_clust_inv_cov
            )
            try:
                # Use correct predictions to get threshold per class and all
                emb_dist_thr_class = {
                    int(k): np.quantile(
                        emb_mah_dist[dl_k].min(axis=1)[
                            emb_mah_dist[dl_k].argmin(axis=1) == k
                        ],
                        0.99
                    ).item()
                    for k in set(clf_y[dl_k])
                }
                emb_dist_thr_all = np.quantile(
                    emb_mah_dist[dl_k].min(axis=1)[
                        emb_mah_dist[dl_k].argmin(axis=1) == clf_y[dl_k]
                    ],
                    0.99
                ).item()
                proj_dist_thr_class = {
                    int(k): np.quantile(
                        proj_mah_dist[dl_k].min(axis=1)[
                            proj_mah_dist[dl_k].argmin(axis=1) == k
                        ],
                        0.99
                    ).item()
                    for k in set(clf_y[dl_k])
                }
                proj_dist_thr_all = np.quantile(
                    proj_mah_dist[dl_k].min(axis=1)[
                        proj_mah_dist[dl_k].argmin(axis=1) == clf_y[dl_k]
                    ],
                    0.99
                ).item()
            except IndexError:
                emb_dist_thr_all = 0
                emb_dist_thr_class = {int(k): 0 for k in set(clf_y[dl_k])}
                proj_dist_thr_all = 0
                proj_dist_thr_class = {int(k): 0 for k in set(clf_y[dl_k])}
            metric_dict |= {'emb_dist_thr_all': float(emb_dist_thr_all)}
            metric_dict |= {'emb_dist_thr_class': emb_dist_thr_class}
            metric_dict |= {'proj_dist_thr_all': float(proj_dist_thr_all)}
            metric_dict |= {'proj_dist_thr_class': proj_dist_thr_class}
        else:
            emb_mah_dist[dl_k] = get_mah_dist_from_emb(
                emb_x[dl_k], emb_clust_m, emb_clust_inv_cov
            )
            proj_mah_dist[dl_k] = get_mah_dist_from_emb(
                proj_x, proj_clust_m, proj_clust_inv_cov
            )
        emb_dist_min[dl_k] = emb_mah_dist[dl_k].min(axis=1)
        proj_dist_min[dl_k] = proj_mah_dist[dl_k].min(axis=1)
        if 'ood' in dl_k:
            ood_y[dl_k] = np.ones_like(clf_y[dl_k])
        else:
            ood_y[dl_k] = np.zeros_like(clf_y[dl_k])
        emb_ood_res_one = binary_clf_metrics_min_dist(
            emb_dist_min[dl_k], ood_y[dl_k], emb_dist_thr_all
        )
        metric_dict |= {
            f'ood_{dl_k}_{k}_emb_one': v for k, v in emb_ood_res_one.items()
        }
        emb_ood_res_class = binary_clf_metrics_dist(
            emb_mah_dist[dl_k], ood_y[dl_k], emb_dist_thr_class
        )
        metric_dict |= {
            f'ood_{dl_k}_{k}_emb_class': v
            for k, v in emb_ood_res_class.items()
        }

        proj_ood_res_one = binary_clf_metrics_min_dist(
            proj_dist_min[dl_k], ood_y[dl_k], proj_dist_thr_all
        )
        metric_dict |= {
            f'ood_{dl_k}_{k}_proj_one': v for k, v in proj_ood_res_one.items()
        }
        proj_ood_res_class = binary_clf_metrics_dist(
            proj_mah_dist[dl_k], ood_y[dl_k], proj_dist_thr_class
        )
        metric_dict |= {
            f'ood_{dl_k}_{k}_proj_class': v
            for k, v in proj_ood_res_class.items()
        }

        if config['cluster_embedding']:
            for cluster_algo in config['cluster_algos']:
                metrics_cluster = cluster_embedding(
                    emb_x[dl_k], clf_y[dl_k], cluster_algo
                )
                metric_dict |= {
                    f'{cluster_algo}_{dl_k}_{k}': v
                    for k, v in metrics_cluster.items()
                }

    emb_ood_res_one_all = binary_clf_metrics_min_dist(
        np.concatenate(
            [v for k, v in emb_dist_min.items() if k != 'train'], axis=0
        ),
        np.concatenate([v for k, v in ood_y.items() if k != 'train'], axis=0),
        emb_dist_thr_all
    )
    metric_dict |= {
        f'ood_all_{k}_emb_one': v for k, v in emb_ood_res_one_all.items()
    }
    emb_ood_res_class_all = binary_clf_metrics_dist(
        np.concatenate(
            [v for k, v in emb_mah_dist.items() if k != 'train'], axis=0
        ),
        np.concatenate([v for k, v in ood_y.items() if k != 'train'], axis=0),
        emb_dist_thr_class
    )
    metric_dict |= {
        f'ood_all_{k}_emb_class': v for k, v in emb_ood_res_class_all.items()
    }

    proj_ood_res_one_all = binary_clf_metrics_min_dist(
        np.concatenate(
            [v for k, v in proj_dist_min.items() if k != 'train'], axis=0
        ),
        np.concatenate([v for k, v in ood_y.items() if k != 'train'], axis=0),
        proj_dist_thr_all
    )
    metric_dict |= {
        f'ood_all_{k}_proj_one': v for k, v in proj_ood_res_one_all.items()
    }
    proj_ood_res_class_all = binary_clf_metrics_dist(
        np.concatenate(
            [v for k, v in proj_mah_dist.items() if k != 'train'], axis=0
        ),
        np.concatenate([v for k, v in ood_y.items() if k != 'train'], axis=0),
        proj_dist_thr_class
    )
    metric_dict |= {
        f'ood_all_{k}_proj_class': v for k, v in proj_ood_res_class_all.items()
    }

    if config['viz_embedding']:
        logging.info("Visualizing embedding space")
        visualize_embedding(
            emb_x, clf_y,
            label_to_name={v: k for k, v in data.y_target_map.items()},
            algo='tsne', save_path=log_dir / 'embedding.png',
            kg_emb_dict=kg_emb_dict
        )

    # Make sure director exists
    log_dir.mkdir(parents=True, exist_ok=True)
    yaml_dump(metric_dict, log_dir / 'metrics.yaml')

    # Save config
    config['model_summary'] = str(model)
    yaml_dump(config, log_dir / 'config.yaml')

    if save_model:
        torch.save(model, log_dir / 'model.pt')


if __name__ == '__main__':
    with open('configs/config.yaml') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    main(config, save_model=True)
