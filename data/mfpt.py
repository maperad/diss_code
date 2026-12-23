'''
Bearing fault classification data from MFPT
https://mftp.org/fault-data-sets
'''

from pathlib import Path
import os

import torch

from data.base import DataPrep

import pandas as pd
from scipy.io import loadmat
from scipy.signal import decimate


BALL_PASS_FREQ = {
    'bpfi': 4.755,
    'bpfo': 3.245
}


def MFPT_load_data(path):
    '''
    Args:
        path: Path to MFPT data
    Out:
        data: Raw dicitionary of all MFPT condition data
    '''
    allFolders = os.listdir(path)
    folders = [i for i in allFolders if i.endswith('Conditions')]
    data = {}
    for f in folders:
        allFiles = os.listdir(path / f)
        typeFiles = [i for i in allFiles if i.endswith('.mat')]
        for i in typeFiles:
            data[i] = loadmat(path / f / i)
    return data


def process_MFPT(
        path, segmentLength, downSample=False, dsSR=None, return_df=False
):
    '''
    Args:
        path: Path to MFPT data
        segmentLength: Length of single partitions
        downSample: True -> Downsample signals to dsSR sample rate
        dsSR: Sample rate to which to downsample
    Out:
        df: Dataframe of partitioned MFPT condition data
    '''
    dataDict = MFPT_load_data(path)
    dic = {}
    data = {}
    data['sig'] = {}
    data['sampR'] = {}
    data['shafR'] = {}
    idx = 0
    for k in dataDict.keys():
        if k.startswith('base'):
            data['sig'][k] = dataDict[k]['bearing'][0, 0][1].reshape(-1)
            data['sampR'][k] = int(dataDict[k]['bearing'][0, 0][0])
            data['shafR'][k] = int(dataDict[k]['bearing'][0, 0][3])
        else:
            data['sig'][k] = dataDict[k]['bearing'][0, 0][2].reshape(-1)
            data['sampR'][k] = int(dataDict[k]['bearing'][0, 0][3])
            data['shafR'][k] = int(dataDict[k]['bearing'][0, 0][0])
        if downSample == 'downAndExtend':
            downSmpl = data['sampR'][k] // dsSR
            for i in range(downSmpl):
                nK = k + '_' + str(i)
                data['sig'][nK] = data['sig'][k][i:-1:downSmpl]
                # data['sig'][nK] = decimate(data['sig'][k][i:], q=downSmpl)
                data['sampR'][nK] = data['sampR'][k]
                data['shafR'][nK] = data['shafR'][k]
        elif downSample == 'down':
            downSmpl = data['sampR'][k] // dsSR
            data['sig'][k] = decimate(data['sig'][k], q=downSmpl)
    for k in data['sig'].keys():
        nSamplePoints = len(data['sig'][k])
        nSegments = nSamplePoints // segmentLength
        kPos = str.split(k, '_')[0]
        kLabels = [k, kPos, data['sampR'][k], data['shafR'][k]]
        for segment in range(nSegments):
            segmentData = data['sig'][k][
                segmentLength * segment:segmentLength*(segment+1)
            ]
            segOut = kLabels + list(segmentData)
            dic[idx] = segOut
            idx += 1
    labelCols = ["FileName", "Position", "SampleRate", "ShaftRate"]
    mapPos = {
        'OuterRaceFault': 1,
        'InnerRaceFault': 2,
        'baseline': 0
    }
    df = pd.DataFrame(dic).T
    for i in range(len(labelCols)):
        df.rename(columns={df.columns[i]: labelCols[i]}, inplace=True)
    df.insert(
        df.columns.get_loc('Position') + 1,
        'PositionNum',
        df.Position.map(mapPos)
    )
    if return_df:
        return df
    else:
        dict_out = {}
        labelCols.append('PositionNum')
        for col in labelCols:
            dict_out[col] = df[col].values
        dict_out['x'] = df.loc[:, 4:].values
        dict_out['mapPos'] = mapPos
        dict_out['ShaftRate'] = df['ShaftRate'].values
        dict_out['rpm'] = dict_out['ShaftRate'] * 60
        return dict_out


class MFPT(DataPrep):
    def __init__(
            self, path_to_dataset: str, force_reload: bool = False,
            kg_name: str = None, seed: int = None
    ):
        super().__init__(force_reload, seed)

        self.kg_name = None
        self.bpfo = None
        self.bpfi = None
        self.bsf = None
        self.kurtosis = None
        self.score = False

        self.mfpt_path = Path(path_to_dataset)

        self.ball_pass_freqs = BALL_PASS_FREQ

    def get_euclidean_data(
            self, segment_length: int, ood_faults: list[str] = []
    ) -> None:
        self.ood_faults = ood_faults
        self.segment_length = segment_length
        self.sample_rate = 48000
        self.obs_time = segment_length/self.sample_rate

        mfpt_dict = process_MFPT(
            self.mfpt_path, segment_length,
            downSample='downAndExtend', dsSR=self.sample_rate
        )

        self.x = torch.tensor(mfpt_dict['x'].astype(float))[:, None, :]
        self.y = torch.tensor(mfpt_dict['PositionNum'])
        self.rpm = torch.tensor(mfpt_dict['rpm'].astype(float))
        self.n_train_classes = len(self.y.unique()) - len(ood_faults)
        self.y_target_map = {}
        for k, v in mfpt_dict['mapPos'].items():
            if k == 'OuterRaceFault':
                self.y_target_map['OR'] = v
            elif k == 'InnerRaceFault':
                self.y_target_map['IR'] = v
            elif k == 'baseline':
                self.y_target_map['Normal'] = v
        # Pos map = target map because position is only fault type
        self.y_pos_map = self.y_target_map

    def _get_rel_data_names(self) -> list[str]:
        rel_data_names = ['x', 'rpm', 'y', 'y_score', 'y_kg_emb']
        if self.score:
            rel_data_names.extend(['bpfi', 'bpfo', 'kurtosis'])
        return rel_data_names

    def get_hierarchy_dict(self):
        # Note: MFPT dataset does not have a hierarchy, so return empty dict
        return {}
