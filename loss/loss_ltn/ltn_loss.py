import torch

# from axioms import ScoreAxioms
from loss.loss_ltn.axioms import ScoreAxioms, ClfAxioms


class AxiomLoss():
    def __init__(self):

        self.softmax = torch.nn.Softmax(dim=1)

        def calc_prob(raw_net_ouptut):
            return self.softmax(raw_net_ouptut)

        def get_pos_prob(probs, y_pos):
            out = torch.sum(probs * y_pos, dim=1)
            # Apparently some values are slightly above 1 or below 0
            # due to float accuracy issues (i think)
            out[out > 1] = 1
            out[out < 0] = 0
            return out

        self.calc_prob = calc_prob
        self.get_pos_prob = get_pos_prob

        def __call__(self, **kwargs):
            raise NotImplementedError


class ClfAxiomLoss(AxiomLoss, ClfAxioms):
    def __init__(self, device):

        AxiomLoss.__init__(self)

        ClfAxioms.__init__(self, device, self.calc_prob, self.get_pos_prob)

    def __call__(self, net_out_unnormalized, y, y_label_mapping=None):
        return 1 - self.clf_compute_sat(
            net_out_unnormalized, y, y_label_mapping
        )


class ScoreAxiomLoss(AxiomLoss, ScoreAxioms):
    def __init__(self, device, obs_time, thr_fault, thr_healthy):

        AxiomLoss.__init__(self)

        ScoreAxioms.__init__(
            self, device, self.calc_prob, self.get_pos_prob, obs_time,
            thr_fault, thr_healthy
        )

    def __call__(
            self, net_out_unnormalized, rpm, y_label_mapping,
            scores=None, net_in=None
    ):
        score_sat = self.score_compute_sat(
            out_unnormalized=net_out_unnormalized, rpm=rpm,
            y_label_mapping=y_label_mapping, scores=scores, x=net_in
        )
        return 1 - score_sat
