from pytorch_metric_learning.losses import SupConLoss
from pytorch_metric_learning import distances
from pytorch_metric_learning.utils import common_functions as c_f
from pytorch_metric_learning.utils import loss_and_miner_utils as lmu
from torch.nn import MSELoss, BCEWithLogitsLoss


class KGLoss():
    def __init__(self, distance='cosine', name='kg'):
        # Set distance metric
        if distance == 'cosine':
            distance = distances.CosineSimilarity()
        elif distance == 'euclidean':
            distance = distances.LpDistance(
                normalize_embeddings=False, p=2, power=1
            )
        elif distance == 'snr':
            distance = distances.SNRDistance(
                normalize_embeddings=False, power=1
            )
        # Initialize loss function
        self.name = name
        if name in ['kg', 'kg_supcon', 'supcon']:
            # Original loss from KG Loss paper
            self.loss = SupConLoss(distance=distance)
        elif name == 'kg_self_dist':
            # Adds distance calcuation between kg and self
            self.loss = SupConLossSelfDist(distance=distance)
        elif name == 'kg_mse':
            self.loss = MSELoss()
        elif name == 'kg_bce':
            self.loss = BCEWithLogitsLoss()
        else:
            raise ValueError(f'Loss name {name} not recognized')

    def __call__(self, embeddings, y_label, y_kg_emb):
        if self.name in ['kg', 'kg_self_dist']:
            return self.loss(
                embeddings, y_label, ref_emb=y_kg_emb
            )
        elif self.name == 'kg_supcon':
            # Sum original supcon loss and kg loss
            return (
                self.loss(embeddings, y_label)
                + self.loss(embeddings, y_label, ref_emb=y_kg_emb)
            )
        elif self.name in ['kg_mse', 'kg_bce']:
            return self.loss(embeddings, y_kg_emb)
        elif self.name == 'supcon':
            return self.loss(embeddings, y_label)


class SupConLossSelfDist(SupConLoss):
    def __init__(self, temperature=0.1, **kwargs):
        super().__init__(temperature=temperature, **kwargs)

    def _compute_loss(self, mat, pos_mask, neg_mask):
        if pos_mask.bool().any() and neg_mask.bool().any():

            #############################
            # Adjustment MPR:
            pos_mask.fill_diagonal_(1)  # calc dist between kg and self
            neg_mask.fill_diagonal_(0)
            # Remaining code is the same
            #############################

            # if dealing with actual distances, use negative distances
            if not self.distance.is_inverted:
                mat = -mat
            mat = mat / self.temperature
            mat_max, _ = mat.max(dim=1, keepdim=True)
            mat = mat - mat_max.detach()  # for numerical stability

            denominator = lmu.logsumexp(
                mat, keep_mask=(pos_mask + neg_mask).bool(), add_one=False,
                dim=1
            )
            log_prob = mat - denominator
            mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / (
                pos_mask.sum(dim=1) + c_f.small_val(mat.dtype)
            )

            return {
                "loss": {
                    "losses": -mean_log_prob_pos,
                    "indices": c_f.torch_arange_from_size(mat),
                    "reduction_type": "element",
                }
            }
        return self.zero_losses()
