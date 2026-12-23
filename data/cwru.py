'''
Bearing fault classification data from Case Western Reserve University (CWRU).
https://engineering.case.edu/bearingdatacenter
'''

import torch
import numpy as np
from pathlib import Path
import copy
from pathlib import Path
import logging
import re

import pandas as pd
import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate

from utils import extract_letters, load_pickled_file, save_pickled_file

from data.base import DataPrep

BALL_PASS_FREQ = {
    'DE': {
        'bpfi': 5.4152,
        'bpfo': 3.5848,
        'bsf': 2.3576  # CWRU site says 4.7135
    },
    'FE': {
        'bpfi': 4.9469,
        'bpfo': 3.0530,
        'bsf': 3.9874
    }
}

RPM_MAPPING = {
    '0': 1797,
    '1': 1772,
    '2': 1750,
    '3': 1730
}


def get_x_y(df_cwru, y_col, label_mapping=None):
    '''
    Get features (X) and labels (y) from CWRU bearing dataframe.

    Args:
        data: CWRU bearing dataframe
        y_col: Target column name

    Returns:
        X: Features
        y: Labels
    '''
    sig_cols = [col for col in df_cwru.columns if isinstance(col, int)]
    X = df_cwru.loc[:, sig_cols].astype(float).values
    if label_mapping is None:
        label_mapping = {k: v for v, k in enumerate(df_cwru[y_col].unique())}
    y = df_cwru[y_col].map(label_mapping).values
    return X, y, label_mapping


def cwru_load(
        path, measure_type, sample_rate, segment_length,
        force_reload=False, out='df'
        ):
    '''
    Load faulty and healthy CWRU data for specific bearing into dataframe.
    Signals are downsampled to sample_rate and split into signals of size
    segment_length.

    Parameters:
    ----------
    path: Path
        Path to CWRU data
    measure_type: str
        Which sensor is used (FE_time or DE_time or all)
    sample_rate: int
        Sample rate to which the original signal is downsampled
    segment_length: int
        Length into which the orignal signals are segmented
    force_reload: bool
        Force reload from source

    Returns:
    ----------
    df_cwru: pd.DataFrame
        Dataframe with segmented signals
    '''
    path = Path(path)
    # dom = path.name.split('_')[-1]
    # if dom == 'DE':
    #     measure_type = 'DE_time'
    # elif dom == 'FE':
    #     measure_type = 'FE_time'
    path_data = path.parent
    if out == 'df':
        df_fault = _cwru_to_df(
            path,
            segment_length,
            measure_type,
            sample_rate,
            force_reload
        )
        df_normal = _cwru_to_df(
            path_data / 'Normal',
            segment_length,
            measure_type,
            sample_rate,
            force_reload
        )
        df_cwru = pd.concat(
            [df_fault, df_normal], axis=0
        ).reset_index(drop=True)
        return df_cwru
    elif out == 'dict':
        data_fault = _cwru_load_raw_data(
            path,
            measure_type,
            force_reload
        )
        data_normal = _cwru_load_raw_data(
            path_data / 'Normal',
            measure_type,
            force_reload
        )
        data = {**data_fault, **data_normal}
        dic_cwru = _raw_to_segmented(data, segment_length, sample_rate)
        return dic_cwru


def _cwru_load_raw_data(path, measure_type, force_reload=False):
    '''
    Load raw CWRU data and return dictionary from matlab files.

    Parameters:
    ----------
    path: Path
        Path to CWRU data
    measure_type: str
        Which sensor is used (FE_time or DE_time or all)
    force_reload: bool
        Force reload from source

    Returns:
    ----------
    data: dict
        Dictionary with CWRU data
    '''
    dom = path.name
    file_name = f'cwru_{dom}_{measure_type}_data.pkl'
    if (path / file_name).is_file() and not force_reload:
        logging.info('Load %s.', file_name)
        data = load_pickled_file(path / file_name)
        return data
    logging.info(f'Load CWRU {dom} data from source.')
    all_files = path.glob('*.mat')
    data = {}
    for i in all_files:
        name = i.name
        tmp_data = loadmat(i)
        if measure_type == 'all':
            data[name] = {
                k.split('_')[1]: v.squeeze()
                for k, v in tmp_data.items()
                if k.endswith('FE_time') or k.endswith('DE_time')
            }
        else:
            data[name] = {
                k.split('_')[1]: v.squeeze()
                for k, v in tmp_data.items() if k.endswith(measure_type)
            }
    save_pickled_file(data, path / file_name)
    return data


def _raw_to_segmented(data, segment_length, sample_rate=12):
    # Initialize results dictionary
    dic_cwru = {
        'Fault': [],
        'Position': [],
        'Size': [],
        'PositionSize': [],
        'RPM': []
    }
    for s in data[list(data.keys())[0]].keys():
        dic_cwru[f"X_{s}"] = []

    # Fill results dictionary
    for f, signal_dict in data.items():

        # Get labels
        is_normal = f.startswith('Normal')
        if is_normal:
            fault = 'Normal'
            size = 'Normal'
            pos = 'Normal'
            pos_size = 'Normal'
        else:
            fault = 'Fault'
            size = re.search(r"([0-9]{3})", f)[1]
            if size == '028':
                # Exclude 028 bearing faults
                continue
            pos = re.search(r'([A-Z]*)', f)[1]
            pos_size = f"{size}{pos}"
        rpm = re.search(r"(\d+)(?!.*\d)", f)[1]

        # Get signals segments for each sensor
        for s, v in signal_dict.items():
            if is_normal:
                if 48 != sample_rate:
                    down_sample = 48 // sample_rate
                    v = decimate(v, q=down_sample)
            n_sample_points = len(v)
            n_segments = n_sample_points // segment_length
            segment_list = []
            for segment in range(n_segments):
                segment_data = v[
                    segment_length * segment:segment_length*(segment+1)
                ]
                segment_list.append(segment_data)
            dic_cwru[f"X_{s}"].append(np.array(segment_list))

        # Add labels
        len_segments = len(segment_list)
        dic_cwru['Fault'] += [fault] * len_segments
        dic_cwru['Position'] += [pos] * len_segments
        dic_cwru['Size'] += [size] * len_segments
        dic_cwru['PositionSize'] += [pos_size] * len_segments
        dic_cwru['RPM'] += [rpm] * len_segments

    # Transform lists to arrays
    for k, v in dic_cwru.items():
        if k.startswith('X_'):
            dic_cwru[k] = np.concatenate(v, axis=0)
        else:
            dic_cwru[k] = np.array(v)

    return dic_cwru


def _cwru_to_df(
        path, segment_length, measure_type, sample_rate=12, force_reload=False
):
    '''
    Transform CWRU dictionary to dataframe and split signals
    in segments of specified length.

    Args:
        path: Path to CWRU_xx data
        segment_length: Length into which signals are segmented
        measure_type: Which sensor is used (FE_time or DE_time)
        sample_rate: Sample rate which to downsample Normal signal to (kHz)
        force_reload: Force reload from source

    Returns:
        df_cwru: Dataframe with CWRU_xx data
    '''
    is_normal = str(path).endswith('Normal')
    name_mapping = {
        'B': 'Ball',
        'IR': 'InnerRace',
        'OR': 'OuterRace',
        'N': 'Normal'
    }
    size_mapping = {
        '007': 'Small',
        '014': 'Medium',
        '021': 'Large'
    }

    path = Path(path)
    data = _cwru_load_raw_data(path, measure_type, force_reload)
    if len(list(data[list(data.keys())[0]].keys())) == 1:
        data_old = copy.deepcopy(data)
        data = {
            k: v[list(v.keys())[0]] for k, v in data_old.items()
        }
        del data_old
    else:
        raise NotImplementedError(
            "Multiple sensors found in raw data."
            " -> Dataframe construction not yet implemented for this."
            " Specify measure_type to DE_time or FE_time."
        )
    dic_cwru = {}
    idx = 0
    if is_normal:
        if 48000 != sample_rate:
            down_sample = 48 // sample_rate
            for k in list(data.keys()):
                # Downsample from 48kHz to sample_rate
                data[k] = decimate(data[k], q=down_sample)
    for k, data_k in data.items():
        n_sample_points = len(data_k)
        n_segments = n_sample_points // segment_length
        # k_pos = name_mapping[re.search(r'([A-Z]*)', k)[1]]
        if is_normal:
            k_fault = 'Normal'
            k_error_size = 'Normal'
            k_pos = 'Normal'
            k_pos_err = 'Normal'
        else:
            k_pos = name_mapping[re.search(r'([A-Z]*)', k)[1]]
            k_fault = 'Fault'
            k_error_size = re.search(r"([0-9]{3})", k)[1]
            # Exclude 028 bearing faults:
            if k_error_size == '028':
                continue
            k_error_size = size_mapping[k_error_size]
            k_pos_err = f"{k_error_size}{k_pos}"
        k_rpm = re.search(r"(\d+)(?!.*\d)", k)[1]
        k_labels = [k, k_fault, k_pos, k_error_size, k_rpm, k_pos_err]
        for segment in range(n_segments):
            segment_data = data_k[
                segment_length * segment:segment_length*(segment+1)
            ]
            seg_out = k_labels + list(segment_data)
            dic_cwru[idx] = seg_out
            idx += 1
    df_cwru = pd.DataFrame(dic_cwru).T
    label_cols = [
        "FileName", "Fault", "Position", "Size", "RPM", "PositionSize"
    ]
    for i, col in enumerate(label_cols):
        df_cwru.rename(columns={df_cwru.columns[i]: col}, inplace=True)

    return df_cwru


class CWRU(DataPrep):
    def __init__(
            self,
            path_to_dataset: dict = None,
            force_reload: bool = False,
            kg_name: str = None,
            seed: int = None
    ):
        super().__init__(force_reload, seed)

        self.kg_name = kg_name.split('/')[-1]
        self.bpfo = None
        self.bpfi = None
        self.bsf = None
        self.kurtosis = None
        self.score = False

        self.cwru_path_de = Path(path_to_dataset['DE'])
        self.cwru_path_fe = Path(path_to_dataset['FE'])

        self.rpm = None
        self.y_pos_map = None
        self.y_target_map = None
        self.y_pos_to_target_map = None

        self.ball_pass_freqs = BALL_PASS_FREQ
        self.rpm_mapping = RPM_MAPPING

    def get_hierarchy_dict(self):
        fault = {
            str(k): 'Fault' if k != 'Normal' else 'Normal'
            for k in self.y_target_map.keys()
        }
        fault_pos = {}
        for k in self.y_target_map.keys():
            fault_pos |= {str(k): 'Ball'} if k.endswith('B') else {}
            fault_pos |= {str(k): 'Inner'} if k.endswith('IR') else {}
            fault_pos |= {str(k): 'Outer'} if k.endswith('OR') else {}
        fault_pos |= {'Normal': 'Normal'}
        fault_size = {}
        for k in self.y_target_map.keys():
            fault_size |= {str(k): '007'} if k.startswith('007') else {}
            fault_size |= {str(k): '014'} if k.startswith('014') else {}
            fault_size |= {str(k): '021'} if k.startswith('021') else {}
        fault_size |= {'Normal': 'Normal'}
        self.y_hierarchy_dict = {
            'fault': fault, 'fault_pos': fault_pos, 'fault_size': fault_size
        }

    def _load_cwru_dict(
            self, sample_rate: int = 12, segment_length: int = 256,
            fault_pos: list = ['DE']
    ) -> dict:
        cwru_dict = {}
        for pos in fault_pos:
            if pos == 'DE':
                data_path = self.cwru_path_de
            elif pos == 'FE':
                data_path = self.cwru_path_fe
            cwru_dict[pos] = cwru_load(
                data_path, 'all', sample_rate, segment_length,
                force_reload=self.FORCE_RELOAD, out='dict'
            )

            cwru_dict[pos]['RPM'] = np.vectorize(
                self.rpm_mapping.get
            )(cwru_dict[pos]['RPM'])

        return cwru_dict

    def _mapping_target_label_to_pos(
            self, y_target_map: dict, y_pos_map: dict
    ) -> dict:
        '''
        Create a mapping from target labels (e.g. PositionSize) to bearing
        fault position.

        Args:
            y_target_map (dict): Mapping from target label strings to integers.
            y_pos_map (dict): Mapping from position label strings to integers.

        Returns:
            dict: Mapping from target label integers to position integers.
        '''
        map_to_pos = {}
        for k, v in y_target_map.items():
            k_pos = extract_letters(k)
            map_to_pos[v] = y_pos_map[k_pos]
        return map_to_pos

    def _get_mapping(
            self, cwru_dict: dict, target: str
    ) -> tuple[dict, dict, dict]:
        y_pos_map = self._y_str_to_int_label_mapping(cwru_dict['Position'])
        y_target_map = self._y_str_to_int_label_mapping(cwru_dict[target])
        y_target_to_pos_map = self._mapping_target_label_to_pos(
            y_target_map, y_pos_map
        )
        return (y_pos_map, y_target_map, y_target_to_pos_map)

    def _dict_to_tensors(
            self, cwru_dict: dict, sensor_pos: list, target_class: str,
            y_target_map: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = []
        for pos in sensor_pos:
            x.append(
                torch.tensor(cwru_dict[f"X_{pos}"], dtype=torch.float32)
            )
        x = torch.stack(x, dim=1)
        y = self._y_str_to_int(cwru_dict[target_class], y_target_map)
        rpm = torch.tensor(cwru_dict['RPM'], dtype=torch.long)
        return (x, y, rpm)

    def get_euclidean_data(
            self, sample_rate: int, segment_length: int,
            sensor_pos: list, fault_pos: list, target_class: str,
            ood_faults: list[str] = []
    ) -> None:
        self.sensor_pos = sensor_pos
        self.n_sensors = len(sensor_pos)
        self.ood_faults = ood_faults
        self.fault_pos = fault_pos
        self.target_class = target_class
        self.segment_length = segment_length
        self.sample_rate = sample_rate
        self.obs_time = segment_length/sample_rate/1000
        data_path = Path(
            f"data/euclidean/cwru/{sample_rate}"
            f"_{segment_length}_{target_class}"
            f"_tar{''.join(fault_pos)}"
            f"_sen{''.join(sensor_pos)}"
            f"_ood_{self.ood_faults}.pt"
        )
        if (not self.FORCE_RELOAD) and data_path.exists():
            data_dict = self.load_euclidean_data(data_path)
            self.x = data_dict['x']
            self.y = data_dict['y']
            self.rpm = data_dict['rpm']
            self.y_pos_map = data_dict['y_pos_map']
            self.y_target_map = data_dict['y_target_map']
            self.y_pos_to_target_map = data_dict['y_pos_to_target_map']
        else:
            cwru_dict = self._load_cwru_dict(
                sample_rate, segment_length, fault_pos
            )
            self.y_pos_map, \
                self.y_target_map, \
                self.y_pos_to_target_map = self._get_mapping(
                    cwru_dict[fault_pos[0]], target_class
                )
            self.x, self.y, self.rpm = self._dict_to_tensors(
                cwru_dict[fault_pos[0]], sensor_pos, target_class,
                self.y_target_map
            )
            if len(ood_faults) > 0:
                # Reorder labels to have ood faults at the end
                self._reorder_labels_ood_faults(ood_faults)
            self.save_euclidean_data(
                {'x': self.x, 'y': self.y, 'rpm': self.rpm,
                 'y_pos_map': self.y_pos_map,
                 'y_target_map': self.y_target_map,
                 'y_pos_to_target_map': self.y_pos_to_target_map},
                data_path
            )
        self.n_train_classes = len(self.y.unique()) - len(ood_faults)

    def _get_rel_data_names(self) -> list[str]:
        rel_data_names = ['x', 'rpm', 'y', 'y_score', 'y_kg_emb']
        if self.score:
            rel_data_names.extend(['bpfi', 'bpfo', 'bsf', 'kurtosis'])
        return rel_data_names

    def _split_data_by_phase(
            self,
            phase_len: dict,
            train_phase_len: int,
            split_type: str = 'phase'
    ) -> dict:
        '''
        Split data into phases.

        Args:
            phase_len (dict): Dictionary with phase length for each rotation
                speed
            train_phase_len (int): Length of the train phase
            split_type (str): Type of split (phase, uniform, one)

        Returns:
            x_s_p (dict): Dictionary with signals for each sensors and phase
        '''
        if split_type == 'one':
            self.n_phases = 1
            return {
                s: {'p1': self.x[:, i, :]}
                for i, s in enumerate(self.sensor_pos)
            }

        self.n_phases = self.x.shape[2] // train_phase_len + 1
        phases = [f'p{i+1}' for i in range(self.n_phases)]
        x_s_p = {
            s: {p: torch.zeros((len(self.y), train_phase_len)) for p in phases}
            for s in self.sensor_pos
        }
        for i, s in enumerate(self.sensor_pos):
            phase = {
                p: [] for p in phases
            }
            if split_type == 'phase':
                for r in self.rpm.unique():
                    if i == 0:
                        # Only get for first sensor
                        idx = torch.where(self.rpm == r)[0]
                        p_len = phase_len[r.item()]
                    for j, p in enumerate(phase.keys()):
                        start = j*p_len
                        end = (j+1)*p_len
                        p_sig = self.x[idx, i, start:end]
                        if p_sig.shape[1] < train_phase_len:
                            x_s_p[s][p][idx, :p_sig.shape[1]] = p_sig
                        else:
                            # Cut of the end of the signal
                            x_s_p[s][p][idx] = p_sig[:, :train_phase_len]
            elif split_type == 'uniform':
                phase_len = self.x.shape[2] // len(phases)
                for j, p in enumerate(phase.keys()):
                    start = j*phase_len
                    end = (j+1)*phase_len
                    p_sig = self.x[:, i, start:end]
                    x_s_p[s][p] = p_sig

        return x_s_p

    def transform_to_graph_data(
            self, edge_attr: bool = True, graph_type: str = 'hetero',
            split_type: str = 'phase'
    ) -> None:
        '''
        Takes the euclidean data (self.y, self.x, self.rpm) and
        transforms it into graph data. Saves graphs as graph list
        in a file and adds it to the object.

        Args:
            edge_attr (bool): Whether to include edge attributes
            graph_type (str): Type of graph (hetero or homo)
        '''
        graph_path = Path(
            f"data/graphs/cwru_test/{self.sample_rate}"
            f"_{self.segment_length}_{self.target_class}"
            f"_tar{'_'.join(self.fault_pos)}"
            f"_sen{'_'.join(self.sensor_pos)}"
            f"_split_{split_type}"
            f"_{graph_type}_edge_{edge_attr}.pt"
        )
        if (not self.FORCE_RELOAD) and graph_path.exists():
            self.graph_list = self.load_graphs(graph_path)
            self.n_phases = self.graph_list[0]['n_phases']
        else:
            time = np.arange(self.segment_length) / (self.sample_rate * 1000)
            phase_len = {
                r: int(sum(time < 1/(r/60)))
                for r in np.unique(self.rpm)
            }  # one rotation represents one phase

            max_phase_len = 417

            x_s_p = self._split_data_by_phase(
                phase_len, max_phase_len, split_type=split_type
            )

            additional_info = {
                'y_score': self.y_score,
                'y_kg_emb': self.y_kg_emb,
                'rpm': self.rpm,
                'x': self.x
            }

            if self.score:
                additional_info |= {
                    'bpfi': self.bpfi,
                    'bpfo': self.bpfo,
                    'bsf': self.bsf,
                    'kurtosis': self.kurtosis
                }

            self.graph_list = self._create_phase_graph(
                x_s_p, self.y, edge_attr, graph_type,
                additional_info=additional_info
            )

            self.save_graphs(self.graph_list, graph_path)
