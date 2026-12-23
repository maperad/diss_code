import torch
import torch.nn as nn
from torchsummary import summary

from loss.loss_calc import loss_calc, loss_combine

from models.base import BaseModel


class NnBase(BaseModel):

    def __init__(
            self, n_classes: int, input_dim: int, input_channels: int,
            projection_dim: int, embedding_dim: int = None, domain_adap=False,
            parts: list = ['clf'], dataset: str = None, use_emb: bool = False,
            score_axiom: bool = False, split_type: str = 'one',
            y_label_mapping: dict = None, model_type: str = 'CNN'
    ):
        super().__init__(
            n_classes, projection_dim, embedding_dim, parts, use_emb,
            domain_adap, score_axiom, y_label_mapping
        )

        self.input_dim = input_dim
        self.input_channels = input_channels

        if split_type in ['one', 'phase']:
            self.split_type = split_type
        else:
            raise NotImplementedError(
                f"Split type '{split_type}' not implemented."
            )

        if model_type == 'CNN':
            # Select the correct projection network based on the dataset
            if dataset == 'CWRU':
                self.net_proj = EncCnnCWRU(
                    input_channels, input_dim, projection_dim, split_type
                )
            elif dataset == 'PHM22Rockdrill':
                self.net_proj = EncCnnPHM22Rockdrill(
                    projection_dim, split_type
                )
            elif dataset == 'PHMAP23Spacecraftpropulsion':
                self.net_proj = EncCnnPHMAP23Spacecraftpropulsion(
                    input_channels, input_dim, projection_dim, split_type
                )
            elif dataset == 'MFPT':
                self.net_proj = EncCnnCWRU(
                    input_channels, input_dim, projection_dim, split_type
                )
            else:
                raise NotImplementedError(
                    f'Dataset {dataset} not implemented.'
                )

        elif model_type == 'MLP_LTN_Paper':
            self.net_proj = EncMlpLtnPaper(input_dim)

        elif model_type == 'CNN_LTN_Paper':
            self.net_proj = EncCnnLtnPaper(input_channels, input_dim)

        else:
            raise NotImplementedError(
                f'Model type {model_type} not implemented.'
            )

    def get_summary(self, input):
        device = next(self.parameters()).device
        summary(
            self, (input[0].shape[0], input[0].shape[1]),
            device=device.type
        )

    def _epoch_step_body(
            self, data, device, mode, criterion_dict, criterion_weight, epoch
    ):
        data = {k: v.to(device) for k, v in data.items()}
        if self.score_axiom:
            potential_scores = ['bpfi', 'bpfo', 'bsf', 'kurtosis']
            data['scores'] = {
                k: data[k]
                for k in potential_scores
                if k in data
            }
            for k in data['scores'].keys():
                del data[k]
        out = self(data['x'], mode)
        if mode == 'clf':
            out_emb, out_clf = None, out
        elif mode == 'embedding':
            out_emb, out_clf = out  # actually out_clf = out_score
        loss_dict = loss_calc(
            criterion_dict,
            out_clf=out_clf,
            out_emb=out_emb,
            criterion_weight=criterion_weight,
            epoch=epoch,
            y_label_mapping=self.y_label_mapping,
            **data
        )
        loss_dict['loss_total'] = loss_combine(
            loss_dict, criterion_weight, epoch
        )
        return loss_dict, out_clf, out_emb


class EncCnnLtnPaper(torch.nn.Module):

    def __init__(self, input_channels, input_dim):

        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=9),
            nn.ELU(alpha=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ELU(alpha=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return x.squeeze()


class EncMlpLtnPaper(torch.nn.Module):

    def __init__(self, input_dim):

        super().__init__()
        self.lin = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ELU(alpha=1),
            nn.Linear(32, 32),
            nn.ELU(alpha=1),
            nn.Linear(32, 16)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lin(x)
        return x.squeeze()


class EncCnnCWRU(torch.nn.Module):

    def __init__(self, input_channels, input_dim, projection_dim, split_type):

        super().__init__()
        if split_type == 'one':
            self.n_parts = 1
            kernel = 12
        elif split_type == 'phase':
            self.n_parts = 2
            kernel = 6

        self.conv = nn.ModuleDict({
            str(k): nn.Sequential(
                nn.Conv1d(input_channels, 64, kernel),
                nn.LeakyReLU(0.5),
                nn.MaxPool1d(kernel_size=kernel, stride=2),
                nn.Dropout1d(p=0.1),
                nn.Conv1d(64, 32, kernel),
                nn.LeakyReLU(0.5),
                nn.MaxPool1d(kernel_size=kernel, stride=2),
                nn.Dropout1d(p=0.1),
                nn.Conv1d(32, 16, kernel),
                nn.LeakyReLU(0.5),
                nn.MaxPool1d(kernel_size=kernel, stride=2),
                nn.Dropout1d(p=0.1),
                nn.Conv1d(16, 8, kernel),
                nn.LeakyReLU(0.5),
                nn.MaxPool1d(kernel_size=kernel, stride=2),
                nn.Dropout1d(p=0.1),
                nn.Flatten()
            )
            for k in range(self.n_parts)
        })

        with torch.no_grad():
            x_in = torch.zeros(1, input_channels, input_dim)
            crop_len = x_in.shape[2] // self.n_parts
            flat_output_dim = self.conv['0'](x_in[:, :, 0:crop_len]).shape[1]
        conv_out_dim = flat_output_dim * self.n_parts

        self.lin_layers = nn.Sequential(
            nn.Linear(conv_out_dim, projection_dim),
            nn.LeakyReLU(0.5)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        crop_len = x.shape[2] // self.n_parts
        for i in range(self.n_parts):
            start = i * crop_len
            end = (i + 1) * crop_len
            features.append(
                self.conv[str(i)](x[:, :, start:end])
            )
        features = torch.cat(features, dim=1)
        features = self.lin_layers(features)
        return features


class EncCnnPHM22Rockdrill(torch.nn.Module):
    '''
    Implementation based on the following paper:
    @article{kim2023domain,
        title={
            Domain adaptation based fault diagnosis under variable
            operating conditions of a rock drill
        },
        author={
            Kim, Yong Chae and Kim, Taehun and Ko, Jin Uk and Lee, Jinwook
            and Kim, Keon
        },
        journal={International Journal of Prognostics and Health Management},
        volume={14},
        number={2},
        year={2023}
    }
    '''
    def __init__(self, projection_dim: int, split_type: str):
        super().__init__()
        if split_type == 'one':
            self.n_parts = 1
        elif split_type == 'phase':
            self.n_parts = 3
        self.n_domains = 8

        self.conv = nn.ModuleDict({
            str(k): nn.Sequential(
                nn.Conv1d(
                    3, 16, kernel_size=15, stride=1,
                    padding=7,
                ),
                nn.BatchNorm1d(16),
                nn.ReLU(),
                nn.Conv1d(
                    16, 32, kernel_size=15, stride=1,
                    padding=7,
                ),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(
                    32, 64, kernel_size=7, stride=1, padding=3
                ),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Conv1d(
                    64, 128, kernel_size=7, stride=1, padding=3,
                ),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(
                    128, 256, kernel_size=3, stride=1, padding=1,
                ),
                nn.Flatten()
            ) for k in range(self.n_parts)
        })

        flat_output_dim = 57600 // self.n_parts  # 19200

        for k in range(self.n_parts):
            self.conv[str(k)].add_module(
                'fc', nn.Sequential(
                    nn.Linear(flat_output_dim, 512),
                    nn.ReLU()
                )
            )

        self.lin_layers = nn.Sequential(
            nn.Linear(self.n_parts*512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, projection_dim),
            nn.BatchNorm1d(projection_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        crop_len = x.shape[2] // self.n_parts
        for i in range(self.n_parts):
            start = i * crop_len
            end = (i + 1) * crop_len
            features.append(
                self.conv[str(i)](x[:, :, start:end])
            )
        features = torch.cat(features, dim=1)
        features = self.lin_layers(features)
        return features


class EncCnnPHMAP23Spacecraftpropulsion(EncCnnCWRU):

    def __init__(self, input_channels, input_dim, projection_dim, split_type):
        super().__init__(input_channels, input_dim, projection_dim, split_type)
