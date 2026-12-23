import yaml
import copy
import itertools
from datetime import datetime
import argparse
from tqdm import tqdm

from main import main
from utils_eval import single_experiment_run


def run_experiments(
        dataset, cuda_device, exp_name, test=False, start=0, save_models=False
):

    # Load config files #######################################################

    with open('configs/config_experiments.yaml') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    with open('configs/config_loss_options.yaml') as file:
        config_loss = yaml.load(file, Loader=yaml.FullLoader)

    experiment_name = (f"{datetime.now().strftime('%Y-%m-%d')}_{exp_name}")
    config['experiment_name'] = experiment_name
    config['cuda_device'] = cuda_device

    ###########################################################################

    # General settings (Same for all datasets) ################################
    # (Same for all datasets)

    config['dataset'] = dataset
    random_seeds = [67,  87, 660,  71, 695, 950, 516, 685, 641, 320]
    if test:
        random_seeds = [1, 2]
    model_types = ['CNN', 'GNN']
    config['data']['train_size'] = 0.8

    ###########################################################################

    # Dataset specific settings ###############################################

    # Batch size
    batch_size = {
        'CWRU': 128, 'PHM22Rockdrill': 128, 'PHMAP23Spacecraftpropulsion': 16
    }

    # Training epochs
    epochs = {
        'CWRU': 200, 'PHM22Rockdrill': 100, 'PHMAP23Spacecraftpropulsion': 200
    }
    if test:
        # Test script with less epochs
        epochs = {
            'CWRU': 2, 'PHM22Rockdrill': 2, 'PHMAP23Spacecraftpropulsion': 2
        }

    # Training settings
    train_settings = {
        'CWRU': [], 'PHM22Rockdrill': [], 'PHMAP23Spacecraftpropulsion': []
    }
    for i in [2, 3, 4]:
        train_settings['CWRU'].extend(
            list(itertools.combinations(['0', '1', '2', '3'], i))
        )
    for i in [2, 3, 4]:
        # Ensure 4 is always in the train settings
        train_settings['PHMAP23Spacecraftpropulsion'].extend(
            [
                comb for comb in itertools.combinations([1, 2, 3, 4], i)
                if 4 in comb
            ]
        )
    train_settings['PHM22Rockdrill'] = [
        [0], [4], [7],
        [0, 1], [3, 4], [6, 7],
        [0, 1, 2], [3, 4, 5], [5, 6, 7],
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 2, 3, 4], [3, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 5, 6, 7]
    ]

    # Set data options
    config['data']['batch_size'] = batch_size[dataset]
    train_settings_lists = train_settings[dataset]
    data_options = [
        (seed, train_setting, model_type)
        for seed in random_seeds
        for train_setting in train_settings_lists
        for model_type in model_types
    ]

    ###########################################################################

    # Model specific settings (Same for all datasets) #########################
    losses = [
        # CE Clf
        {'clf': {'epochs': epochs[dataset], 'losses': {
                 'Clf-CE': config_loss['Clf-CE']}}}
    ]
    gnn_options = [
        # # split_type, cnn_pre, domain_adap, loss, graph_type

        # CNN + Phase + CE + hetero
        ('phase', True, False, losses[0], 'hetero'),

        # CNN + Phase + CE + homo
        ('phase', True, False, losses[0], 'homo'),

        # Phase + CE + hetero
        ('phase', False, False, losses[0], 'hetero'),

        # CNN + One + CE + hetero
        ('one', True, False, losses[0], 'hetero'),
    ]
    cnn_options = [
        # domain_adap, loss
        (False, losses[0], 'one'),  # CNN + CE
        (False, losses[0], 'phase'),  # CNN + CE
    ]
    # Add scores as features
    # Needs to be added manually is then true/false for all experiments
    config['data']['CWRU']['add_scores_as_features'] = False

    ###########################################################################

    # Run experiments #########################################################
    data_config = config['data'][dataset]
    n_runs = int(
        len(data_options)/len(model_types)
        * (len(gnn_options) + len(cnn_options))
    )
    run = 1
    config['verbose'] = False

    p_bar = tqdm(data_options)

    for (
        seed, train_setting, model_type
    ) in p_bar:
        config['seed'] = seed
        data_config['train_settings'] = train_setting
        data_config['load']['ood_faults'] = "Not used"
        data_config['kg_path'] = "Not used"
        config['data'][dataset] = data_config
        config['model']['type'] = model_type
        model_config = config['model'][model_type]
        if model_type == 'GNN':
            gnn_bar = tqdm(gnn_options, leave=False, desc="GNN")
            for split_type, cnn_pre, domain_adap, loss, graph_type in gnn_bar:
                single_run_config = copy.deepcopy(config)
                model_config['graph']['split_type'] = split_type
                model_config['graph']['graph_type'] = graph_type
                model_config['cnn_pre'] = cnn_pre
                model_config['domain_adap'] = domain_adap
                single_run_config['model'] = {
                    'type': model_type,
                    model_type: model_config
                }
                single_run_config['loss'] = loss
                if run >= start:
                    single_experiment_run(
                        single_run_config, run, n_runs, dataset, main,
                        save_models=save_models
                    )
                run += 1
        elif model_type == 'CNN':
            cnn_bar = tqdm(cnn_options, leave=False, desc="CNN")
            for domain_adap, loss, split_type in cnn_bar:
                single_run_config = copy.deepcopy(config)
                model_config['domain_adap'] = domain_adap
                model_config['split_type'] = split_type
                single_run_config['model'] = {
                    'type': model_type,
                    model_type: model_config
                }
                single_run_config['loss'] = loss
                if run >= start:
                    single_experiment_run(
                        single_run_config, run, n_runs, dataset, main,
                        save_models=save_models, verbose=False
                    )
                run += 1


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset', type=str, default='PHMAP23Spacecraftpropulsion'
    )
    parser.add_argument('--cuda_device', type=int, default=0)
    parser.add_argument('--exp_name', type=str, default='test')
    parser.add_argument('--test', action="store_true")
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--save_models', action="store_true")
    args = parser.parse_args()
    run_experiments(
        args.dataset, args.cuda_device, args.exp_name, args.test, args.start,
        args.save_models
    )
