import argparse
import yaml
from datetime import datetime
from tqdm import tqdm

from main import main
from itertools import product, combinations


def run_model_function_experiments(
        dataset, cuda_device, exp_name, start=0,
        save_models=False, setting_transfer=False, data_frac=False
):
    """
    Run experiments for including knowledge about the model function.
    """

    # Load config files #######################################################

    with open('configs/config_experiments.yaml') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    experiment_name = (f"{datetime.now().strftime('%Y-%m-%d')}_{exp_name}")
    config['experiment_name'] = 'model_function/' + experiment_name
    config['cuda_device'] = cuda_device
    config['verbose'] = False

    ###########################################################################

    # General settings #######################################################

    config['dataset'] = dataset
    config['data']['batch_size'] = 32
    config['data']['force_reload'] = False
    random_seeds = [67,  87, 660,  71, 695, 950, 516, 685, 641, 320]
    model_types = ['CNN', 'MLP_LTN_Paper']

    if data_frac:
        train_fracs = [0.1, 0.3, 0.5, 0.7, 0.9]
    else:
        train_fracs = [0.8]

    if setting_transfer:
        train_settings = []
        for i in [1, 2, 3, 4]:
            train_settings.extend(
                list(combinations(['0', '1', '2', '3'], i))
            )
    else:
        if dataset == 'CWRU':
            train_settings = [['0', '1', '2', '3']]
        elif dataset == 'MFPT':
            train_settings = [[1500]]

    add_feature_scores = [True, False]

    ###########################################################################

    # Dataset specific settings ###############################################

    config['data']['CWRU'] = {
        'train_settings': None,
        'setting': 'rpm',
        'path_to_dataset': {
            'FE': 'path/to/dataset/CWRU_FE',  # TODO Set to your path
            'DE': 'path/to/dataset/CWRU_DE'  # TODO Set to your path
        },
        'kg_path': 'Not used',
        'load': {
            'sample_rate': 12,
            'segment_length': 1200,
            'target_class': 'Position',
            'fault_pos': ['DE'],
            'sensor_pos': ['DE'],
            'ood_faults': []
        }
    }

    config['data']['MFPT'] = {
        'setting': 'rpm',
        'train_settings': [1500],
        'kg_path': None,
        'load': {
            'segment_length': 4800,
            'ood_faults': []
        }
    }

    ###########################################################################

    # Model specific settings (Same for all datasets) #########################

    config['model']['MLP_LTN_Paper'] = {
        'domain_adap': False,
        'split_type': 'one'
    }

    config['model']['CNN'] = {
        'domain_adap': False,
        'split_type': 'one'
    }

    config_loss = {
        'clf': {
            'epochs': 100,
            'losses': {}
        }
    }

    losses = [
        # CE
        {
            'Clf-CE': {
                'params': {},
                'weight_schedule': {
                    'name': 'const_weight', 'params': {'const': 1.0}
                }
            }
        },
        # LTN data
        {
            'Clf-Axiom': {
                'params': {},
                'weight_schedule': {
                    'name': 'const_weight', 'params': {'const': 1.0}
                }
            }
        },
        # LTN data + knowledge without weight schedule
        {
            'Clf-Axiom': {
                'params': {},
                'weight_schedule': {
                    'name': 'const_weight', 'params': {'const': 1.0}
                }
            },
            'Score-Axiom': {
                'params': {'thr_fault': 0.49, 'thr_healthy': 0.1},
                'weight_schedule': {
                    'name': 'const_weight', 'params': {'const': 1.0}
                }
            }
        },
        # LTN data + knowledge with first knowledge then data weight schedule
        {
            'Clf-Axiom': {
                'params': {},
                'weight_schedule': {'name': 'second_half', 'params': {}}
            },
            'Score-Axiom': {
                'params': {'thr_fault': 0.49, 'thr_healthy': 0.1},
                'weight_schedule': {'name': 'first_half', 'params': {}}
            }
        },
        # LTN data + knowledge with increasing importance of data weight
        # schedule
        {
            'Clf-Axiom': {
                'params': {},
                'weight_schedule': {'name': 'quarter_up', 'params': {}}
            },
            'Score-Axiom': {
                'params': {'thr_fault': 0.49, 'thr_healthy': 0.1},
                'weight_schedule': {'name': 'quarter_down', 'params': {}}
            }
        },
        # CE data + LTN knowledge without weight schedule
        {
            'Clf-CE': {
                'params': {},
                'weight_schedule': {
                    'name': 'const_weight', 'params': {'const': 1.0}
                }
            },
            'Score-Axiom': {
                'params': {'thr_fault': 0.49, 'thr_healthy': 0.1},
                'weight_schedule': {
                    'name': 'const_weight', 'params': {'const': 1.0}
                }
            }
        },
        # CE data + LTN knowledge with first knowledge then data weight
        # schedule
        {
            'Clf-CE': {
                'params': {},
                'weight_schedule': {'name': 'second_half', 'params': {}}
            },
            'Score-Axiom': {
                'params': {'thr_fault': 0.49, 'thr_healthy': 0.1},
                'weight_schedule': {'name': 'first_half', 'params': {}}
            }
        },
        # CE data + LTN knowledge with increasing importance of data weight
        # schedule
        {
            'Clf-CE': {
                'params': {},
                'weight_schedule': {'name': 'quarter_up', 'params': {}}
            },
            'Score-Axiom': {
                'params': {'thr_fault': 0.49, 'thr_healthy': 0.1},
                'weight_schedule': {'name': 'quarter_down', 'params': {}}
            }
        }
    ]

    ###########################################################################

    # Run experiments #########################################################
    n_runs = int(
        len(model_types) * len(train_fracs) * len(train_settings)
        * len(losses) * len(random_seeds) * len(add_feature_scores)
    )
    run = 1

    experiment_options = product(
        random_seeds, model_types, train_fracs, train_settings, losses,
        add_feature_scores
    )
    for seed, model_type, train_frac, train_setting, loss, feature_scores in \
            tqdm(
                experiment_options,
                total=n_runs,
                desc="Running experiments",
                unit="experiment"
            ):
        config['seed'] = seed
        config['model']['type'] = model_type
        config['data'][dataset]['train_settings'] = train_setting
        if model_type == 'CNN_LTN_Paper':
            config['projection_dim'] = 64
        elif model_type == 'MLP_LTN_Paper':
            config['projection_dim'] = 16
        config['data']['train_size'] = train_frac
        config['data'][dataset]['add_scores_as_features'] = feature_scores
        config_loss['clf']['losses'] = loss
        config['loss'] = config_loss

        # Run experiment
        if run > start:
            main(config, save_models)
        run += 1


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset', type=str, default='CWRU'
    )
    parser.add_argument('--cuda_device', type=int, default=0)
    parser.add_argument('--exp_name', type=str, default='test')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--save_models', action="store_true")
    parser.add_argument(
        '--setting_transfer', action="store_true"
    )
    parser.add_argument(
        '--data_frac', action="store_true"
    )
    args = parser.parse_args()
    run_model_function_experiments(
        args.dataset, args.cuda_device, args.exp_name, args.start,
        args.save_models, args.setting_transfer, args.data_frac
    )
