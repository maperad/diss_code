import matplotlib.pyplot as plt
import torch


class BearingClfScorer():
    '''
    Score calculater base class for bearing classification
    for a specific bearing. Based on:
    https://papers.phmsociety.org/index.php/phme/article/view/3329
    '''

    def envelope_signal(self, signal):
        '''
        Calculate amplitude envelope of input signal.

        Args:
            signal: Input signal

        Returns:
            amplitude_envelope: Amplitude envelope of input signal
        '''
        analytic_signal = self.torch_hilbert_transform(signal)
        amplitude_envelope = torch.abs(analytic_signal)
        return amplitude_envelope

    def torch_hilbert_transform(self, signal):
        """
        Compute the Hilbert transform of a 1D signal using PyTorch functions.
        Alterntaive to scipy.signal.hilbert

        The Hilbert transform of a signal x(t) is given by:
        H[x(t)] = (1/pi) * P.V. integral(-inf to inf) [x(tau) / (t - tau)] dtau

        Args:
            signal: Input signal.

        Returns:
            hilbert_signal: Hilbert transform of the input signal.
        """
        # Compute the 1D FFT of the signal
        fft_signal = torch.fft.fft(signal)

        # Create a frequency domain mask
        n = signal.shape[-1]
        mask = torch.zeros(n).to(signal.device)
        mask[1:n//2] = 2
        if n % 2 == 0:
            mask[n//2] = 1

        # Apply the Hilbert transform in the frequency domain
        hilbert_fft = fft_signal * mask

        # Compute the inverse FFT to obtain the Hilbert transform
        hilbert_signal = torch.fft.ifft(hilbert_fft)

        return hilbert_signal

    def frequency_domain(self, signal, obs_time):
        '''
        Calculate frequency domain of input signal.

        Args:
            signal: Input signal
            obs_time: Observation time of input signal

        Returns:
            amplitudes: Amplitude values of input signal
            frequencies: Frequency values of input signal
        '''
        n = signal.shape[1]
        sampling_rate = n/obs_time
        amplitudes = torch.abs(torch.fft.rfft(signal))
        frequencies = torch.fft.rfftfreq(
            n, d=1/sampling_rate
        ).to(signal.device)
        return frequencies, amplitudes

    def moving_average(self, signal, window_size):
        '''
        Calculate moving average of input signal.

        Args:
            signal: Input signal
            window_size: Size of moving average window

        Returns:
            moving_average: Moving average of input signal
        '''
        window_size = window_size.to(int)

        moving_avg_results = []
        min_output_length = max(
            signal.shape[1] - torch.max(window_size) + 1, 0
        )
        for sig, wind in zip(signal, window_size):
            moving_avg = torch.nn.AvgPool1d(kernel_size=wind.item(), stride=1)
            moving_avg_results.append(
                moving_avg(sig.view(1, 1, -1)).squeeze()[:min_output_length]
            )
        return torch.vstack(moving_avg_results)

    def calc_expected_fault_freq(self, rps, freq_type, max_freq=500):
        '''
        Calculate expected fault frequency for a given fault type.

        Args:
            rps: Rotations per second
            freq_type: Frequency type type (bpfi, bpfo, bsf)
            max_freq: Maximum frequency to take into account

        Returns:
            Expected n fault frequencies
        '''
        fault_freq = torch.zeros(len(rps))
        k = 0
        expected_fault_freqs = []
        while all(fault_freq <= max_freq):
            fault_freq = k * rps * getattr(self, freq_type)
            expected_fault_freqs.append(fault_freq[:, None])
            k += 1
        return expected_fault_freqs

    def value_expected_peaks_i(
            self, mov_avg, amplitudes, frequencies, expected_freq, delta
    ):
        '''
        Calculate the weighted value of expected peaks in the
        frequency domain.

        Args:
            mov_avg: Moving average of input signal
            amplitudes: Amplitude values of input signal
            frequencies: Frequency values of input signal
            expected_freq: Expected fault frequency
            delta: Delta value for expected fault frequency

        Returns:
            avg_val_exp_peaks_i: Average value of expected peaks in the
                frequency domain
            exp_peaks_i: Boolean mask for expected peaks in the frequency
                domain
        '''
        exp_peaks_i = (
            (amplitudes > 2.5*mov_avg) *
            (torch.abs(frequencies - expected_freq) < delta)
        )
        n_exp_peaks_i = exp_peaks_i.sum(axis=1)
        val_exp_peaks_i = torch.nansum(
            torch.where(exp_peaks_i, amplitudes, torch.nan),
            axis=1
        )
        avg_val_exp_peaks_i = val_exp_peaks_i / n_exp_peaks_i
        avg_val_exp_peaks_i[torch.isnan(avg_val_exp_peaks_i)] = 0
        return avg_val_exp_peaks_i, exp_peaks_i

    def value_non_expected_peaks_i(
            self, mov_avg, amplitudes, frequencies,
            expected_freq, expected_freq_minus_1, delta
    ):
        '''
        Calculate the weighted value of non-expected peaks in the
        frequency domain.

        Args:
            mov_avg: Moving average of input signal
            amplitudes: Amplitude values of input signal
            frequencies: Frequency values of input signal
            expected_freq: Expected fault frequency
            expected_freq_minus_1: Previous expected fault frequency
            delta: Delta value for expected fault frequency

        Returns:
            avg_val_non_exp_peaks_i: Average value of non-expected
                peaks in the frequency domain
            non_exp_peaks_i: Boolean mask for non-expected peaks in the
                frequency domain
        '''
        non_exp_peaks_i = (
            (amplitudes > 2.5*mov_avg) *
            ((expected_freq_minus_1 + delta) < frequencies) *
            (frequencies < (expected_freq - delta))
        )
        n_non_exp_peaks_i = non_exp_peaks_i.sum(axis=1)
        val_non_exp_peaks_i = torch.nansum(
            torch.where(non_exp_peaks_i, amplitudes, torch.nan),
            axis=1
        )
        avg_val_non_exp_peaks_i = val_non_exp_peaks_i / n_non_exp_peaks_i
        avg_val_non_exp_peaks_i[torch.isnan(avg_val_non_exp_peaks_i)] = 0
        return avg_val_non_exp_peaks_i, non_exp_peaks_i

    def value_peaks(
            self, mov_avg, amplitudes, frequencies, expected_fault_freqs, delta
    ):
        '''
        Calculate the weighted value of expected and non-expected peaks in the
        frequency domain.

        Args:
            mov_avg: Moving average of input signal
            amplitudes: Amplitude values of input signal
            frequencies: Frequency values of input signal
            expected_fault_freqs: Expected fault frequencies
            delta: Delta value for expected fault frequencies

        Returns:
            val_exp_peaks: Weighted value of expected peak
            pos_exp_peaks: Boolean mask for expected peaks
            val_non_exp_peaks: Weighted value of non-expected peaks
            pos_non_exp_peaks: Boolean mask for non-expected peaks
        '''
        # Initialize lists to store weighted values for expected and
        # non-expected peaks
        exp_peaks = []
        non_exp_peaks = []

        # Calculate weighted values for non-expected peaks for each expected
        # fault frequency
        for i, expected_freq in enumerate(expected_fault_freqs):
            exp_peaks.append(
                self.value_expected_peaks_i(
                    mov_avg, amplitudes, frequencies, expected_freq, delta
                )
            )

            if i == 0:
                # If it is the first expected fault frequency, there is no
                # previous expected fault frequency
                expected_freq_minus_1 = 0
            else:
                expected_freq_minus_1 = expected_fault_freqs[i-1]
            non_exp_peaks.append(
                self.value_non_expected_peaks_i(
                    mov_avg, amplitudes, frequencies,
                    expected_freq, expected_freq_minus_1, delta
                )
            )

        # Calculate weighted value for non-expected peaks that appear after the
        # last expected fault frequency
        non_exp_peaks.append(
            self.value_non_expected_peaks_i(
                mov_avg, amplitudes, frequencies,
                torch.inf, expected_fault_freqs[-1], delta
            )
        )

        # Sum up the weighted values for expected and non-expected peaks
        val_exp_peaks, pos_exp_peaks = zip(*exp_peaks)
        val_exp_peaks = torch.sum(torch.vstack(val_exp_peaks), axis=0)
        val_non_exp_peaks, pos_non_exp_peaks = zip(*non_exp_peaks)
        val_non_exp_peaks = torch.sum(torch.vstack(val_non_exp_peaks), axis=0)

        return (
            val_exp_peaks, pos_exp_peaks,
            val_non_exp_peaks, pos_non_exp_peaks
        )

    def kurtosis(self, signal):
        '''
        Calculate kurtosis of input signal.

        Args:
            signal: Input signal

        Returns:
            kurt: Kurtosis of input signal
        '''
        mean = torch.mean(signal, dim=1)[:, None]
        std = torch.std(signal, dim=1)[:, None]

        # Calculate fourth central moment
        fourth_moment = torch.mean((signal - mean)**4, dim=1)[:, None]
        kurt = fourth_moment / (std**4)

        # Subtract 3 for the excess kurtosis
        # (compared to normal distribution)
        kurt = kurt - 3.0

        return kurt.squeeze()

    def calc_score(self, signal, rpm, obs_time, score_type, max_freq=500):
        '''
        Calculate score for a fault type for a given signal.

        Args:
            signal: Input signal
            rpm: Rotations per minute
            obs_time: Observation time of input signal
            score_type: Score type (bpfi, bpfo, bsf, kurtosis)
            max_freq: Maximum frequency to take into account

        Returns:
            score: Score for a fault type for a given signal
        '''
        if score_type == 'kurtosis':
            # Calculate kurtosis of input signal
            return self.kurtosis(signal)

        # Calculate revolutions per second (rps)
        # from revolutions per minute (rpm)
        rps = rpm / 60

        # Generate the envelope signal
        env_signal = self.envelope_signal(signal)

        # Calculate the frequency domain representation of the envelope signal
        frequencies, amplitudes = self.frequency_domain(env_signal, obs_time)

        # Calculate the moving average of amplitudes using window size
        # based on rps
        mov_avg = self.moving_average(amplitudes, window_size=rps)

        # Truncate the frequencies and amplitudes to the same
        # length as moving average
        frequencies = frequencies[:mov_avg.shape[1]]
        amplitudes = amplitudes[:, :mov_avg.shape[1]]

        # Only take into account frequencies above 1.5*rps and below max_freq
        # Different rps very close together -> no influence on score
        mask = (frequencies > 1.5*rps.max()) & (frequencies <= max_freq)
        mov_avg = mov_avg[:, mask]
        amplitudes = amplitudes[:, mask]
        frequencies = torch.tile(frequencies[mask], (amplitudes.shape[0], 1))

        # Calculate the delta value for expected fault frequencies
        delta = (rps / 2)[:, None]

        # Calculate the expected fault frequencies
        expected_fault_freqs = self.calc_expected_fault_freq(
            rps, score_type, max_freq
        )

        # Calculate the weighted values for expected and non-expected peaks
        val_exp_peaks, _, val_non_exp_peaks, _ = self.value_peaks(
            mov_avg, amplitudes, frequencies, expected_fault_freqs, delta
        )

        # Calculate the score based on weighted values
        score = (val_exp_peaks / (val_exp_peaks + val_non_exp_peaks))
        score[torch.isnan(score)] = 0

        return score

    def calc_all_scores(self, signal, rpm, obs_time, max_freq=500):
        '''
        Calculate all scores for a given signal.

        Args:
            signal: Input signal
            rpm: Rotations per minute
            obs_time: Observation time of input signal
            max_freq: Maximum frequency to take into account

        Returns:
            scores: Scores for all fault types for a given signal
        '''
        scores = {}
        for score_type in ['bpfi', 'bpfo', 'bsf', 'kurtosis']:
            if getattr(self, score_type) is not None:
                scores[score_type] = self.calc_score(
                    signal, rpm, obs_time, score_type, max_freq
                )
        return scores

    def create_y_based_on_score(
            self, y_pos_map: dict, scores: dict
    ) -> torch.Tensor:
        '''
        Create y target vector based on scores. The target vector has the label
        with the highest scorce.

        Args:
            y_pos_map: Mapping of position labels to integers
            scores: Scores for all fault types for a given signal

        Returns:
            y_pos_score: Target vector based on scores
        '''
        y_pos_score = []
        for k in y_pos_map.keys():
            if 'Normal' == k:
                y_pos_score.append(scores['kurtosis'])
            elif 'OR' == k:
                y_pos_score.append(scores['bpfo'])
            elif 'IR' == k:
                y_pos_score.append(scores['bpfi'])
            elif 'B' == k:
                y_pos_score.append(scores['bsf'])
        y_pos_score = torch.stack(y_pos_score).argmax(dim=0)
        return y_pos_score

    def calc_accuracy(self, score_results, true_position):
        '''
        Calculate the accuracy for classification using the scores.

        Args:
            score_results: List of scores for each fault type in order
                [bpfi, bpfo, bsf, kurtosis]
            true_position: True position of fault

        Returns:
            accuracy: Accuracy of classification
        '''
        res = torch.argmax(torch.stack(score_results), dim=0)
        res_str = []
        for i in res:
            if i == 0:
                res_str.append('InnerRace')
            elif i == 1:
                res_str.append('OuterRace')
            elif i == 2:
                res_str.append('Ball')
            elif i == 3:
                res_str.append('Normal')
        return (true_position == res_str).sum() / len(true_position)

    def plot_score(
            self, signal, rpm, obs_time, score_type, true_position,
            max_freq=500, fig_dim=None, colors=None, title=True,
            return_fig=False
    ):
        '''
        Plot the score for given signals.

        Args:
            signal: Input signals (n_signals, n_samples)
            rpm: Rotations per minute
            obs_time: Observation time of input signal
            score_type: Fault type (bpfi, bpfo, bsf)
            true_position: True position of the fault
            max_freq: Maximum frequency to take into account
        '''
        rps = rpm / 60
        segment_length = signal.shape[1]
        env_signal = self.envelope_signal(signal)
        frequencies, amplitudes = self.frequency_domain(env_signal, obs_time)
        amplitudes = amplitudes * (2/segment_length)
        mov_avg = self.moving_average(amplitudes, window_size=rps)
        frequencies = frequencies[:mov_avg.shape[1]]
        amplitudes = amplitudes[:, :mov_avg.shape[1]]

        mask = (frequencies > 1.5*rps.max()) & (frequencies <= max_freq)
        frequencies = frequencies[mask]
        mov_avg = mov_avg[:, mask]
        amplitudes = amplitudes[:, mask]

        mov_avg_x = torch.linspace(
            frequencies[0], frequencies[-1], len(frequencies)
        )

        frequencies = torch.tile(frequencies, (amplitudes.shape[0], 1))

        delta = (rps // 2)[:, None]

        # Calculate the expected fault frequencies
        expected_fault_freqs = self.calc_expected_fault_freq(
            rps, score_type, max_freq
        )
        adj_expected_fault_freqs = torch.tensor(
            torch.concat(expected_fault_freqs, axis=1)
        )

        _, pos_exp_peaks, _, pos_non_exp_peaks = self.value_peaks(
            mov_avg, amplitudes, frequencies, expected_fault_freqs, delta
        )
        adj_pos_exp_peaks = torch.any(torch.stack(pos_exp_peaks), axis=0)
        adj_pos_non_exp_peaks = torch.any(
            torch.stack(pos_non_exp_peaks), axis=0
        )

        scores = {}
        for s_type in ['bpfi', 'bpfo', 'bsf', 'kurtosis']:
            scores[s_type] = self.calc_score(
                signal, rpm, obs_time, s_type, max_freq
            )

        if colors is None:
            c_ma = 'orange'
            c_exp_fault = 'yellow'
            # c_exp_peak = 'green'
            c_peak = 'red'
            c_sig = 'blue'
        else:
            c_ma = colors[8]
            c_exp_fault = colors[2]
            # c_exp_peak = colors[3]
            c_peak = colors[1]
            c_sig = colors[0]

        for i in range(signal.shape[0]):
            if fig_dim is not None:
                fig, ax = plt.subplots(
                    1,
                    1,
                    figsize=(fig_dim[0], fig_dim[1])
                )
            else:
                fig, ax = plt.subplots()
            if title:
                fig.suptitle(f"{score_type} Plot")
                ax.set_title((
                    f'RPM: {rpm[i]}, Position: {true_position[i]}, '
                    f'BPFI: {scores["bpfi"][i]:.4f}, '
                    f'BPFO: {scores["bpfo"][i]:.4f}, '
                    f'BSF: {scores["bsf"][i]:.4f}, '
                    f'Kurtosis: {scores["kurtosis"][i]:.4f}'
                ))
            ax.plot(
                frequencies[i, :], amplitudes[i, :],
                label='Envelope spectrum', color=c_sig
            )
            ax.plot(
                mov_avg_x, mov_avg[i, :], label='Moving average', color=c_ma
            )
            ax.plot(
                mov_avg_x, mov_avg[i, :] * 2.5,
                label='2.5 Moving average', color=c_ma,
                linestyle='dotted'
            )
            ax.vlines(
                adj_expected_fault_freqs[i, :], 0, 0.5,
                label=str.upper(score_type), color=c_exp_fault
            )
            ax.vlines(
                adj_expected_fault_freqs[i, :] + delta[i], 0, 0.5,
                linestyles='--', color=c_exp_fault
            )
            ax.vlines(
                adj_expected_fault_freqs[i, :] - delta[i], 0, 0.5,
                linestyles='--', color=c_exp_fault,
                label=r"$\pm v_r/2$"
            )
            ax.scatter(
                frequencies[i, adj_pos_exp_peaks[i, :]],
                amplitudes[i, adj_pos_exp_peaks[i, :]],
                label='Peak', color=c_peak,
                s=20
            )
            ax.scatter(
                frequencies[i, adj_pos_non_exp_peaks[i, :]],
                amplitudes[i, adj_pos_non_exp_peaks[i, :]],
                color=c_peak,
                s=20,
                # label='Non expected peaks'
            )
            ax.legend()
            ax.set_xlim(frequencies[i, 0], max_freq)
            ax.set_ylim(0, 0.5)
            ax.set_xlabel("Frequency / Hz")
            plt.show()
            if return_fig:
                return fig


class BearingClfScorerWithFreqs(BearingClfScorer):
    '''
    Scorer based on bearing frequencies.
    '''

    def __init__(self, bpfi=None, bpfo=None, bsf=None):
        '''
        Initialize the scorer with bearing frequencies.

        Args:
            bpfi: Ball pass frequency for inner faults
            bpfo: Ball pass frequency for outer faults
            bsf: Ball spin frequency
        '''
        self.bpfi = bpfi
        self.bpfo = bpfo
        self.bsf = bsf


class BearingClfScorerWithGeo(BearingClfScorer):
    '''
    Scorer based on geometric bearing parameters.
    '''

    def __init__(
            self, ball_diameter, pitch_diameter,
            n_rolling_elements, contact_angle
    ):
        '''
        Initialize the scorer with geometric bearing parameters.

        Args:
            ball_diameter: Diameter of rolling element
            pitch_diameter: Pitch diameter
            n_rolling_elements: Number of rolling elements
            contact_angle: Contact angle
        '''
        self.ball_diameter = torch.tensor(ball_diameter)
        self.pitch_diameter = torch.tensor(pitch_diameter)
        self.n_rolling_elements = torch.tensor(n_rolling_elements)
        self.contact_angle = torch.tensor(contact_angle)

        self.bpfi, self.bpfo, self.bsf = self._calc_ball_pass_freq()

    def _calc_ball_pass_freq(self):
        '''
        Calculate ball pass frequencies.
        '''
        # Ball pass frequencies for inner faults
        bpfi = (
            (self.n_rolling_elements/2) *
            (1 + (self.ball_diameter / self.pitch_diameter) *
             torch.cos(self.contact_angle))
        )
        # Ball pass frequencies for outer faults
        bpfo = (
            (self.n_rolling_elements/2) *
            (1 - (self.ball_diameter / self.pitch_diameter)
             * torch.cos(self.contact_angle))
        )
        # Ball spin frequencies
        bsf = (
            (self.pitch_diameter / (2*self.ball_diameter)) *
            (1 - ((self.ball_diameter / self.pitch_diameter) *
                  torch.cos(self.contact_angle))**2)
        )
        return bpfi, bpfo, bsf
