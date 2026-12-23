from functools import partial
import numpy as np
import torch
from typing import Callable


def check_clf_loss_list(loss_list: list) -> None:
    for loss_name in loss_list:
        if loss_name not in ['Clf-CE', 'Score-Axiom']:
            raise ValueError(
                f'Loss {loss_name} not implemented for classification'
            )
    return None


def check_emb_loss_list(loss_list: list) -> None:
    for loss_name in loss_list:
        if loss_name not in ['Emb-KG', 'Score-Axiom']:
            raise ValueError(
                f'Loss {loss_name} not implemented for embedding'
            )
    return None


def loss_calc(
        criterion_dict: dict,
        out_clf: torch.tensor = None,
        out_emb: torch.tensor = None,
        scores: dict = None,
        x: torch.tensor = None,
        rpm: torch.tensor = None,
        setting: torch.tensor = None,
        y: torch.tensor = None,
        y_score: torch.tensor = None,
        y_kg_emb: torch.tensor = None,
        criterion_weight: dict = None,
        epoch: int = None,
        y_label_mapping: dict = None
) -> dict:
    loss_dict = {}
    eps = 1e-6
    for k, v in criterion_dict.items():
        if 'Score-Axiom' == k:
            if criterion_weight[k](epoch=epoch) > eps:
                # Only compute loss if weight is not 0
                # Computation is expensive
                loss_dict[k] = v(
                    net_out_unnormalized=out_clf,
                    rpm=rpm,
                    y_label_mapping=y_label_mapping,
                    scores=scores,
                )
            else:
                loss_dict[k] = torch.tensor(0.0).to(out_clf.device)
        if 'Clf-Axiom' == k:
            if criterion_weight[k](epoch=epoch) > eps:
                # Only compute loss if weight is not 0
                # Computation is expensive
                loss_dict[k] = v(out_clf, y, y_label_mapping)
            else:
                loss_dict[k] = torch.tensor(0.0).to(out_clf.device)
        if 'Score-Clf-Axiom' == k:
            loss_dict[k] = v(out_clf, y_score)
        if 'Score-CE' == k:
            loss_dict[k] = v(out_clf, y_score)
        if 'Clf-CE' == k:
            loss_dict[k] = v(out_clf, y)
        if 'Emb-KG' == k:
            loss_dict[k] = v(out_emb, y, y_kg_emb)
    return loss_dict


def loss_combine(
        loss_dict: dict, loss_weights_dict: dict = None, epoch: int = None
) -> torch.Tensor:
    loss = 0
    for loss_name, loss_val in loss_dict.items():
        if loss_weights_dict is None:
            loss += loss_val
        else:
            loss += loss_val * loss_weights_dict[loss_name](epoch=epoch)
    return loss


def exp_decay(epoch: int, decay_rate: float) -> float:
    return np.exp(-decay_rate * epoch)


def lin_decay(epoch: int, n_epochs: int) -> float:
    return 1 - (epoch / n_epochs)


def first_half(epoch: int, n_epochs: int) -> float:
    if epoch < n_epochs / 2:
        return 1
    else:
        return 0


def second_half(epoch: int, n_epochs: int) -> float:
    if epoch < n_epochs / 2:
        return 0
    else:
        return 1


def quarter_up(epoch: int, n_epochs: int) -> float:
    if epoch < n_epochs / 4:
        return 0
    elif epoch < n_epochs / 2:
        return 0.25
    elif epoch < 3 * n_epochs / 4:
        return 0.75
    else:
        return 1


def quarter_down(epoch: int, n_epochs: int) -> float:
    if epoch < n_epochs / 4:
        return 1
    elif epoch < n_epochs / 2:
        return 0.75
    elif epoch < 3 * n_epochs / 4:
        return 0.25
    else:
        return 0


def const_weight(epoch: int, const: float) -> float:
    return const


def set_weight_schedule(name: str, params: dict) -> Callable:
    if name in [
        'exp_decay', 'const_weight', 'first_half', 'second_half',
        'quarter_up', 'quarter_down'
    ]:
        return partial(globals()[name], **params)
    elif name == 'none':
        return partial(globals()['const_weight'], **params)
    else:
        raise ValueError(f'Weight schedule {name} not implemented')


class MMDLoss(torch.nn.Module):

    def __init__(self, bandwith):
        super().__init__()
        self.bandwith = bandwith

    def kernel(self, x):
        L2_distances = torch.cdist(x, x) ** 2
        nom = -L2_distances[None, ...]
        denom = (2 * self.bandwith ** 2)  # [:, None, None]
        return torch.exp(nom / denom).sum(dim=0)

    def forward(self, x, Y):
        K = self.kernel(torch.vstack([x, Y]))

        x_size = x.shape[0]
        xx = K[:x_size, :x_size].mean()
        xY = K[:x_size, x_size:].mean()
        YY = K[x_size:, x_size:].mean()
        return xx - 2 * xY + YY
