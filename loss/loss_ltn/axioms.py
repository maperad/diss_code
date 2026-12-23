import ltn
import torch

from loss.loss_ltn.bearing_clf_score import BearingClfScorerWithFreqs


class LTNAxioms():
    '''
    Base class for LTN axioms.
    '''

    def __init__(self, device):

        self.pos_constants = {}
        self.positions = ['B', 'IR', 'OR', 'Normal']

        # Define LTN operators
        self.for_all = ltn.Quantifier(
            ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier="f"
        )
        self.sat_agg = ltn.fuzzy_ops.SatAgg()

        self.is_greater = ltn.Function(
            func=lambda x, y: torch.diag(x > y).squeeze()
        )
        self.implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())

        # Else constants and variables are always on 'cuda'
        ltn.device = device

    def init_constants_per_pos(self, y_label_mapping):
        '''
        Initialize position constants.

        Args:
            y_label_mapping: Dictionary for mapping labels to positions
        '''
        n_classes = len(y_label_mapping.keys())

        self.label_mapping = y_label_mapping

        self.pos_constants['B'] = torch.zeros(n_classes)
        self.pos_constants['IR'] = torch.zeros(n_classes)
        self.pos_constants['OR'] = torch.zeros(n_classes)
        self.pos_constants['Normal'] = torch.zeros(n_classes)

        for k, v in y_label_mapping.items():
            if 'B' in k:
                self.pos_constants['B'][v] = 1
            if 'IR' in k:
                self.pos_constants['IR'][v] = 1
            if 'OR' in k:
                self.pos_constants['OR'][v] = 1
            if 'Normal' in k:
                self.pos_constants['Normal'][v] = 1

        self.pos_constants = {
            k: ltn.Constant(v) for k, v in self.pos_constants.items()
        }


class ClfAxioms(LTNAxioms):
    '''
    Classification axioms (amounts to "normal" classification)

    Args:
        calc_prob: Function for calculating probabilities from raw net
            output
        get_label_prob: Function for getting label probabilities from
            probabilities
    '''

    def __init__(self, device, calc_prob, get_label_prob):
        LTNAxioms.__init__(self, device)
        self.calc_prob = calc_prob
        self.predicate = ltn.Predicate(func=get_label_prob)

    def _classification_axioms(self, probs, y, y_label_mapping):
        '''
        Create classification axioms.

        Args:
            y: Target vector
            probs: Label probabilities

        Returns:
            clf_axioms: List of classification axioms
        '''
        clf_axioms = []
        for pos in self.positions:
            pos_labels = []
            for label in y_label_mapping.keys():
                # Get labels for position
                if label.endswith(pos):
                    pos_labels.append(label)
            if len(pos_labels) == 0:
                continue
            # Get indices of labels
            pos_indices = [y_label_mapping[label] for label in pos_labels]
            # Get indices of labels in y
            pos_indices = [i for i in range(len(y)) if y[i] in pos_indices]
            # Get position probabilities
            pos_probs = probs[pos_indices]
            probs_var = ltn.Variable('probs', pos_probs)
            clf_axioms.append(
                self.for_all(
                    probs_var,
                    self.predicate(probs_var, self.pos_constants[pos])
                )
            )
        return clf_axioms

    def clf_compute_sat(self, raw_net_output, y, y_label_mapping=None):
        '''
        Compute satisfiability of classification axioms.

        Args:
            raw_net_output: Raw net output
            y: Target vector
            y_label_mapping: Mapping from labels to positions

        Returns:
            Satisfiability of classification axioms
            (value between 0 and 1)
        '''
        probs = self.calc_prob(raw_net_output)
        clf_axioms = self._classification_axioms(probs, y, y_label_mapping)
        # Delete NaN values from axioms
        # (Happens when specific label is not part of the batch)
        clf_axioms = [
            axiom for axiom in clf_axioms if not torch.isnan(axiom.value)
        ]
        return self.sat_agg(*clf_axioms)


class ScoreAxioms(LTNAxioms):
    '''
    Score axioms based on bearing fault frequencies and kurtosis.

    Args:
        calc_prob: Function for calculating probabilities from raw net
            output
        get_pos_prob: Function for getting probabilities for position
            of fault
        obs_time: Observation time
    '''

    def __init__(
            self, device, calc_prob, get_pos_prob,
            obs_time, thr_fault, thr_healthy
    ):
        super().__init__(device)

        self.scorer = None
        self.obs_time = obs_time
        self.thr_fault = ltn.Constant(
            torch.tensor(thr_fault), trainable=False
        )
        self.thr_healthy = ltn.Constant(
            torch.tensor(thr_healthy), trainable=False
        )

        self.calc_prob = calc_prob
        self.pos_predicate = ltn.Predicate(func=get_pos_prob)

        self.label_mapping = {}

        self.scorer = None

    def init_scorer(self, bpfi=None, bpfo=None, bsf=None):
        '''
        Initialize scorer.

        Args:
            bpfi: Ball pass frequency inner faults
            bpfo: Ball pass frequency outer faults
            bsf: Ball spin frequency
        '''
        self.scorer = BearingClfScorerWithFreqs(bpfi, bpfo, bsf)

    def score_compute_sat(
            self, out_unnormalized, rpm, y_label_mapping,
            scores=None, x=None
    ):
        '''
        Comput satisfiability of score axioms.

        Args:
            out_unnormalized: Raw net output
            rpm: Rotations per minute
            y_label_mapping: Mapping from labels to positions
            scores: Dictionary of scores (optional)
            x: Input data (optional)

       Returns:
            Satisfiability of score axioms (value between 0 and 1)
        '''
        probs = self.calc_prob(out_unnormalized)

        if (scores is None) and (x is None):
            raise ValueError('Either scores or x must be provided.')
        elif (scores is None) and (x is not None):
            scores = self.get_scores(x.squeeze(), rpm)
        elif (scores is not None) and (x is not None):
            raise ValueError('Only one of scores or x can be provided.')
        elif (scores is not None) and (x is None):
            # Transformto LTN variables
            for k, v in scores.items():
                if not isinstance(v, ltn.Variable):
                    scores[k] = ltn.Variable(k, v)
        score_axioms = self._score_axioms(scores, probs, y_label_mapping)

        return self.sat_agg(*score_axioms)

    def get_scores(self, x, rpm):
        '''
        Get scores of input data.

        Args:
            x: Input data
            rpm: Rotations per minute

        Returns:
            scores: Dictionary of scores
        '''
        scores = {}
        for score_type in ['bpfi', 'bpfo', 'bsf', 'kurtosis']:
            scores[score_type] = ltn.Variable(
                score_type,
                self.scorer.calc_score(
                    x, rpm, self.obs_time, score_type
                )
            )
        return scores

    def _score_axioms(self, scores, probs, y_label_mapping):
        '''
        Score axioms classify based on threshhold values.

        Args:
            scores: Dictionary of scores
            probs: Position probabilities

        Returns:
            score_axioms: List of score axioms
        '''
        score_axioms = []
        probs = ltn.Variable('probs', probs)
        for pos in self.positions:
            pos_labels = []
            for label in y_label_mapping.keys():
                # Get labels for position
                if label.endswith(pos):
                    pos_labels.append(label)
            if pos == 'Normal':
                score = 'kurtosis'
            elif pos == 'B':
                score = 'bsf'
            elif pos == 'IR':
                score = 'bpfi'
            elif pos == 'OR':
                score = 'bpfo'
            else:
                raise ValueError(f'Unknown position {pos}')
            if score not in scores.keys():
                continue
            if pos == 'Normal':
                # ForAll x f(x)_krt < thr_healthy -> Pr(x, healthy)
                score_axioms.append(
                    self.for_all(
                        ltn.diag(scores[score], probs),
                        self.implies(
                            self.is_greater(self.thr_healthy, scores[score]),
                            self.pos_predicate(probs, self.pos_constants[pos])
                        )
                    )
                )
            else:
                # ForAll x f(x)_score > thr_fault -> Pr(x, pos)
                score_axioms.append(
                    self.for_all(
                        ltn.diag(scores[score], probs),
                        self.implies(
                            self.is_greater(scores[score], self.thr_fault),
                            self.pos_predicate(probs, self.pos_constants[pos])
                        )
                    )
                )

        return score_axioms
