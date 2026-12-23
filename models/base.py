import torch
from torch.nn import functional as F
from torch.autograd import Function
from torch import nn

from torch_geometric.data import HeteroData, Data

from utils_cluster import kg_centroid_clustering
from utils_eval import calc_clf_metrics
from loss.loss_calc import loss_calc, loss_combine


class FinalLinearLayer(nn.Module):

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.lin = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.lin(x)


class BaseModel(torch.nn.Module):

    def __init__(
            self, n_classes: int, projection_dim: int,
            embedding_dim: int = None, parts: list = ['clf'],
            use_emb: bool = False, domain_adap: bool = False,
            score_axiom: bool = False, y_label_mapping: dict = None
    ):
        super().__init__()
        self.n_classes = n_classes
        self.projection_dim = projection_dim
        self.embedding_dim = embedding_dim
        self.parts = parts
        self.use_emb = use_emb
        self.domain_adap = domain_adap
        self.score_axiom = score_axiom
        self.y_label_mapping = y_label_mapping

        self.net_proj = None

        if 'embedding' in self.parts:
            if self.embedding_dim is not None:
                # Embedding output (only for contrastive loss)
                self.net_embed = FinalLinearLayer(
                    self.projection_dim, self.embedding_dim
                )
            else:
                # Identity function
                self.net_embed = nn.Identity()

            if self.score_axiom:
                # Embedding score output (only for score_axiom from embedding)
                self.net_score = nn.Linear(self.projection_dim, n_classes)
            else:
                # Identity funtion
                self.net_score = nn.Identity()

        if self.use_emb:
            clf_input_dim = self.embedding_dim
        else:
            clf_input_dim = self.projection_dim
        self.net_clf = FinalLinearLayer(clf_input_dim, n_classes)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self.net_proj(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net_embed(self.project(x)), p=2)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        return self.net_score(self.net_project(x))

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        return self.net_clf(self.project(x))

    def forward(self, input, mode: str = 'clf') -> torch.Tensor:
        x_proj = self.project(input)
        if mode == 'embedding':
            return (
                F.normalize(self.net_embed(x_proj), p=2),
                self.net_score(x_proj)
            )
        elif mode == 'clf':
            if self.use_emb:
                return self.net_clf(F.normalize(self.net_embed(x_proj), p=2))
            return self.net_clf(x_proj)

    def get_summary(self, input):
        raise NotImplementedError

    def train_epoch_step(
            self, data_loader, optimizer,
            criterion_dict, criterion_weight,
            mode, epoch
    ):
        if ('embedding' in self.parts) and (mode == 'clf'):
            # Freeze embedding parts -> no gradient update
            # Set to eval for batch norm layers -> no mean/std update
            self.net_proj.eval()
            self.net_embed.eval()
            for param in self.net_proj.parameters():
                param.requires_grad = False
            for param in self.net_embed.parameters():
                param.requires_grad = False
            # Ensure clf part is in train mode
            self.net_clf.train()
            for param in self.net_clf.parameters():
                param.requires_grad = True
            emb_clf = True
        else:
            # Ensure all parts are in train mode
            self.net_proj.train()
            if self.embedding_dim is not None:
                self.net_embed.train()
            self.net_clf.train()
            for param in self.parameters():
                param.requires_grad = True
            emb_clf = False
        device = next(self.parameters()).device
        for data in data_loader:
            # Check if batch size is 1
            # -> skip batch because of batch norm
            if isinstance(data, dict):
                if len(next(iter(data.values()))) == 1:
                    continue
            if isinstance(data, (HeteroData, Data)):
                if len(data) == 1:
                    continue
            optimizer.zero_grad()
            if emb_clf:
                loss_dict, _ = self._epoch_step_body_embclf(
                    data, device, criterion_dict, criterion_weight, epoch
                )
            else:
                loss_dict, _, _ = self._epoch_step_body(
                    data, device, mode, criterion_dict, criterion_weight, epoch
                )
            loss_dict['loss_total'].backward()
            optimizer.step()

    def eval_epoch_step(
            self, data_loader, criterion_dict, criterion_weight,
            mode, epoch, kg_emb_dict=None
    ):
        self.eval()
        device = next(self.parameters()).device
        acc = []
        loss_dict = {}
        if ('embedding' in self.parts) and (mode == 'clf'):
            emb_clf = True
        else:
            emb_clf = False
        with torch.no_grad():
            for data in data_loader:
                if emb_clf:
                    loss_dict_d, out_clf = self._epoch_step_body_embclf(
                        data, device, criterion_dict, criterion_weight, epoch
                    )
                else:
                    loss_dict_d, out_clf, out_emb = self._epoch_step_body(
                        data, device, mode,
                        criterion_dict, criterion_weight, epoch
                    )
                for key, value in loss_dict_d.items():
                    if key not in loss_dict:
                        loss_dict[key] = []
                    loss_dict[key].append(value * len(data['y']))
                if mode == 'clf':
                    acc_d = calc_clf_metrics(
                        data['y'].to('cpu'), out_clf.to('cpu'), acc_only=True
                    )['acc']
                elif mode == 'embedding':
                    if kg_emb_dict is not None:
                        # Evaluate cluster against kg embeddings
                        acc_d = kg_centroid_clustering(
                            out_emb.cpu(),
                            data['y'].cpu(),
                            kg_emb_dict,
                            acc_only=True,
                            dist_metric='cosine'
                        )['acc']
                    else:
                        acc_d = -1
                acc.append(acc_d * len(data['y']))
            acc = sum(acc) / len(data_loader.dataset)
            for key, value in loss_dict.items():
                loss_dict[key] = sum(value) / len(data_loader.dataset)
            return loss_dict, acc

    def _epoch_step_body(
            self, data, device, mode, criterion_dict, criterion_weight, epoch
    ):
        raise NotImplementedError

    def _epoch_step_body_embclf(
            self, data, device, criterion_dict, criterion_weight, epoch
    ):
        data = {k: v.to(device) for k, v in data.items()}
        out_clf = self.net_clf(data['x'])
        loss_dict = loss_calc(
            criterion_dict,
            out_clf=out_clf,
            y=data['y']
        )
        loss_dict['loss_total'] = loss_combine(
            loss_dict, criterion_weight, epoch
        )
        return loss_dict, out_clf

    def get_emb_from_dataloader(self, data_loader, device, embedding=True):
        self.eval()
        with torch.no_grad():
            get_space = self.embed if embedding else self.project
            emb_x = []
            y = []
            for data in data_loader:
                if isinstance(data, (HeteroData, Data)):
                    emb_x.append(get_space(data.to(device)).to('cpu'))
                else:
                    emb_x.append(get_space(data['x'].to(device)).to('cpu'))
                y.append(data['y'].to('cpu'))
            emb_x = torch.cat(emb_x, dim=0).detach().numpy()
            y = torch.cat(y, dim=0).detach().numpy()
            return emb_x, y

    def get_clf_from_dataloader(self, data_loader, device):
        self.eval()
        with torch.no_grad():
            clf_x = []
            y = []
            for data in data_loader:
                if isinstance(data, (HeteroData, Data)):
                    clf_x.append(self(data.to(device), 'clf').to('cpu'))
                else:
                    clf_x.append(self(data['x'].to(device), 'clf').to('cpu'))
                y.append(data['y'].to('cpu'))
            clf_x = torch.cat(clf_x, dim=0).detach().numpy()
            y = torch.cat(y, dim=0).detach().numpy()
            return clf_x, y

    def get_proj_emb_clf_y_from_dataloader(
            self, data_loader, device, embedding=True
    ):
        self.eval()
        with torch.no_grad():
            emb_x = []
            proj_x = []
            clf_x = []
            y = []
            for data in data_loader:
                if isinstance(data, (HeteroData, Data)):
                    proj = self.project(data.to(device))
                if isinstance(data, dict):
                    proj = self.project(data['x'].to(device))
                proj_x.append(proj.to('cpu'))
                if embedding:
                    emb = F.normalize(self.net_embed(proj), p=2)
                    emb_x.append(emb.to('cpu'))
                if self.use_emb:
                    clf = self.net_clf(emb)
                else:
                    clf = self.net_clf(proj)
                clf_x.append(clf.to('cpu'))
                y.append(data['y'].to('cpu'))
            proj_x = torch.cat(proj_x, dim=0).detach().numpy()
            if embedding:
                emb_x = torch.cat(emb_x, dim=0).detach().numpy()
            else:
                emb_x = None
            clf_x = torch.cat(clf_x, dim=0).detach().numpy()
            y = torch.cat(y, dim=0).detach().numpy()
        return proj_x, emb_x, clf_x, y


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer.
    This layer is used to reverse the gradient during backpropagation
    """
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None
