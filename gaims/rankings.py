import zlib
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
from abc import ABC, abstractmethod


class BaseMetric(ABC):
    def __init__(self, name, output_dir="metrics_data"):
        self.name = name
        self.output_dir = output_dir

        self.plot_filename = f"{self.name}_plot.png"
        self.state_filename = f"{self.name}_state.pkl"

        self.history_metrics = []
        self.history_sizes = []
        self.step_counts = []
        self.current_step = 0

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def clear(self):
        """Resets all history for the metric."""
        self.history_metrics = []
        self.history_sizes = []
        self.step_counts = []
        self.current_step = 0
        print(f"[{self.name}] History cleared.")

    def save_state(self):
        """Serializes the metric's history to the current state_filename."""
        filepath = os.path.join(self.output_dir, self.state_filename)
        state = {
            'history_metrics': self.history_metrics,
            'history_sizes': self.history_sizes,
            'step_counts': self.step_counts,
            'current_step': self.current_step,
        }
        state.update(self.get_extra_state())

        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        print(f"[{self.name}] State saved to {filepath}")

    def load_state(self):
        filepath = os.path.join(self.output_dir, self.state_filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                state = pickle.load(f)
            self.history_metrics = state.get('history_metrics', [])
            self.history_sizes = state.get('history_sizes', [])
            self.step_counts = state.get('step_counts', [])
            self.current_step = state.get('current_step', 0)
            self.set_extra_state(state)
            print(f"[{self.name}] State loaded from {filepath}")

    def get_extra_state(self):
        return {}

    def set_extra_state(self, state):
        pass

    @abstractmethod
    def update(self, *args, **kwargs):
        pass

    def plot(self):
        """Generic plotting function using the current plot_filename."""
        if not self.step_counts:
            print(f"[{self.name}] No data to plot.")
            return

        plt.figure(figsize=(10, 5))
        plt.plot(self.step_counts, self.history_metrics, label=f"{self.name} Value")

        if len(self.step_counts) > 10:
            z = np.polyfit(self.step_counts, self.history_metrics, 1)
            p = np.poly1d(z)
            plt.plot(self.step_counts, p(self.step_counts), "r--", alpha=0.5, label="Trend")

        plt.xlabel("Steps")
        plt.ylabel("Metric Value")
        plt.title(f"{self.name} Over Time")
        plt.legend()
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)

        plot_path = os.path.join(self.output_dir, self.plot_filename)
        plt.savefig(plot_path)
        print(f"[{self.name}] Plot saved to {plot_path}")
        plt.show()


# ---------------------------------------------------------
# Compression Based Metrics
# ---------------------------------------------------------
class CompressionMetric(BaseMetric, ABC):
    def __init__(self, name, storage_mode='ram', storage_path="metrics_data"):
        super().__init__(name, output_dir=storage_path)
        self.storage_mode = storage_mode
        self.bin_path = os.path.join(self.output_dir, f"{name}.bin")
        self.buffer = bytearray()

    def clear(self):
        super().clear()
        self.buffer = bytearray()
        if self.storage_mode == 'hdd' and os.path.exists(self.bin_path):
            os.remove(self.bin_path)

    def _append_data(self, data_bytes):
        if self.storage_mode == 'ram':
            self.buffer.extend(data_bytes)
        else:
            with open(self.bin_path, 'ab') as f:
                f.write(data_bytes)

    def _get_full_data(self):
        if self.storage_mode == 'ram': return self.buffer
        if not os.path.exists(self.bin_path): return b""
        with open(self.bin_path, 'rb') as f:
            return f.read()

    @staticmethod
    def _compress_and_measure(data):
        return len(zlib.compress(data)) if len(data) > 0 else 0


class KnowledgeDensity(CompressionMetric):
    """Measures information density of model weights using compression.

    Formula: K(t) = |C(W_t)| / |W_t|

    Where C(W_t) is the compressed representation of weights at time t.
    Lower ratio indicates more redundancy/patterns (learned structure).
    Higher ratio indicates more random/complex weights.

    Args:
        name: Metric name (default: "KnowledgeDensity")
        storage_mode: 'ram' or 'hdd'
        storage_path: Directory for data storage

    Example:
        >>> metric = KnowledgeDensity()
        >>> weights = np.random.rand(100, 100)
        >>> metric.update(weights)
    """

    def update(self, weights_numpy):
        """Update with current model weights.

        Args:
            weights_numpy: Numpy array of model weights
        """
        data_bytes = weights_numpy.tobytes()
        uncompressed_size = len(data_bytes)
        comp_size = self._compress_and_measure(data_bytes)
        ratio = comp_size / uncompressed_size if uncompressed_size > 0 else 0
        self.current_step += 1
        self.step_counts.append(self.current_step)
        self.history_metrics.append(ratio)


class ActionComplexity(CompressionMetric):
    """
    Measures behavioral complexity via compression ratio of action history.

    @f[
    AC(t) = \\frac{|C(A_{1:t})|}{|A_{1:t}|}
    @f]

    where @f$A_{1:t}@f$ is the concatenated action sequence up to time @f$t@f$,
    @f$C(A_{1:t})@f$ is its compressed form, and @f$|\\cdot|@f$ denotes byte length.

    Lower ratio indicates more repetitive/simple behavior; higher indicates complex patterns.
    """
    def update(self, action_numpy):
        data = action_numpy.tobytes()
        self._append_data(data)
        full_data = self._get_full_data()
        comp_size = self._compress_and_measure(full_data)
        raw_size = len(full_data) if len(full_data) > 0 else 1
        self.current_step += 1
        self.step_counts.append(self.current_step)
        self.history_metrics.append(comp_size / raw_size)


class WorldDiscovery(CompressionMetric):
    """Measures novelty in observations via cumulative compression ratio.

    Formula: WD(t) = |C(O_{1:t})| / |O_{1:t}|

    Where O_{1:t} represents all observations up to time t.
    Increasing ratio indicates discovery of novel, incompressible patterns.
    Decreasing ratio indicates redundant/familiar observations.

    Example:
        >>> metric = WorldDiscovery()
        >>> for _ in range(100):
        ...     observation = np.random.randint(0, 255, (84, 84, 3))
        ...     metric.update(observation)
    """
    def update(self, vision_tokens_numpy):
        """Update with latest observation.

        Args:
            vision_tokens_numpy: Numpy array representing visual observation
        """
        data_bytes = vision_tokens_numpy.tobytes()
        self._append_data(data_bytes)
        full_data = self._get_full_data()
        uncompressed_size = len(full_data)
        comp_size = self._compress_and_measure(full_data)
        ratio = comp_size / uncompressed_size if uncompressed_size > 0 else 0
        self.current_step += 1
        self.step_counts.append(self.current_step)
        self.history_metrics.append(ratio)

class Empowerment(CompressionMetric):
    """Measures mutual information between actions and observations using compression.

    Formula: E(t) = (|C(A_{1:t})| + |C(O_{1:t})| - |C(A_{1:t} ⊕ O_{1:t})|) / |O_{1:t}|

    Approximates I(A;O) ≈ H(A) + H(O) - H(A,O) via compression, normalized by data size.
    Higher values indicate stronger action-observation coupling (agent's influence on world).
    Normalized to be scale-invariant.

    Example:
        >>> metric = Empowerment()
        >>> for _ in range(100):
        ...     action = np.array([0, 1])
        ...     observation = np.random.randint(0, 255, (84, 84, 3))
        ...     metric.update(action, observation)
    """

    def __init__(self, name="Empowerment", storage_mode='ram', storage_path="metrics_data"):
        super().__init__(name, storage_mode, storage_path)
        self.act_path = os.path.join(self.output_dir, f"{name}_actions.bin")
        self.tok_path = os.path.join(self.output_dir, f"{name}_tokens.bin")
        self.actions_buffer = bytearray()
        self.tokens_buffer = bytearray()

    def clear(self):
        super().clear()
        self.actions_buffer = bytearray()
        self.tokens_buffer = bytearray()
        if self.storage_mode == 'hdd':
            for p in [self.act_path, self.tok_path]:
                if os.path.exists(p): os.remove(p)

    def _append_separate(self, act_bytes, tok_bytes):
        if self.storage_mode == 'ram':
            self.actions_buffer.extend(act_bytes)
            self.tokens_buffer.extend(tok_bytes)
        else:
            with open(self.act_path, 'ab') as f:
                f.write(act_bytes)
            with open(self.tok_path, 'ab') as f:
                f.write(tok_bytes)

    def _get_separate(self):
        if self.storage_mode == 'ram': return self.actions_buffer, self.tokens_buffer
        a = b"" if not os.path.exists(self.act_path) else open(self.act_path, 'rb').read()
        t = b"" if not os.path.exists(self.tok_path) else open(self.tok_path, 'rb').read()
        return a, t

    def update(self, action_numpy, token_numpy):
        """Update with action and corresponding observation.

        Args:
            action_numpy: Numpy array of action taken
            token_numpy: Numpy array of resulting observation
        """
        act_bytes = action_numpy.tobytes()
        tok_bytes = token_numpy.tobytes()
        self._append_separate(act_bytes, tok_bytes)
        full_act, full_tok = self._get_separate()

        size_a = self._compress_and_measure(full_act)
        size_v = self._compress_and_measure(full_tok)

        # Interleave
        min_len = min(len(full_act), len(full_tok))
        inter = bytearray(2 * min_len)
        inter[0::2], inter[1::2] = full_act[:min_len], full_tok[:min_len]
        size_joint = self._compress_and_measure(inter)

        # Mutual information, normalized by observation size
        total_size = len(full_tok) if len(full_tok) > 0 else 1
        empowerment_score = (size_a + size_v - size_joint) / total_size

        self.current_step += 1
        self.step_counts.append(self.current_step)
        self.history_metrics.append(empowerment_score)


class LearningSpeed(CompressionMetric):
    """Measures rate of learning via change in compression ratio of recent observations.

    Formula: LS(t) = (|C(O_{t-w:t})| / |O_{t-w:t}|) - (|C(O_{t-w-1:t-1})| / |O_{t-w-1:t-1}|)

    Where O_{t-w:t} is a sliding window of recent observations.
    Positive values indicate increasing ratio (new incompressible patterns).
    Negative values indicate decreasing ratio (pattern recognition/learning).

    Args:
        name: Metric name
        window_size: Number of bytes to keep in sliding window
        storage_mode: 'ram' or 'hdd'
        storage_path: Directory for data storage

    Example:
        >>> metric = LearningSpeed(window_size=5000)
        >>> for _ in range(100):
        ...     observation = np.random.randint(0, 255, (84, 84))
        ...     metric.update(observation)
    """
    def __init__(self, name="LearningSpeed", window_size=1000, storage_mode='ram', storage_path="metrics_data"):
        super().__init__(name, storage_mode, storage_path)
        self.window_size = window_size
        self.recent_buffer = bytearray()

    def clear(self):
        super().clear()
        self.recent_buffer = bytearray()

    def get_extra_state(self): return {'recent_buffer': self.recent_buffer}

    def set_extra_state(self, state): self.recent_buffer = state.get('recent_buffer', bytearray())

    def update(self, vision_tokens_numpy):
        data = vision_tokens_numpy.tobytes()
        self._append_data(data)
        self.recent_buffer.extend(data)
        if len(self.recent_buffer) > self.window_size * 2:
            self.recent_buffer = self.recent_buffer[-self.window_size:]

        buffer_size = len(self.recent_buffer)
        if buffer_size > 0:
            comp_size = self._compress_and_measure(self.recent_buffer)
            current_ratio = comp_size / buffer_size
            delta = current_ratio - self.history_sizes[-1] if self.history_sizes else 0
        else:
            current_ratio = 0.0
            delta = 0.0

        self.current_step += 1
        self.step_counts.append(self.current_step)
        self.history_sizes.append(current_ratio)
        self.history_metrics.append(delta)


# ---------------------------------------------------------
# 6. Spike Frequency
# ---------------------------------------------------------
class SpikeFrequency(BaseMetric):
    """
    Detects novelty via statistical outliers in neural activations.

    @f[
    SF(t) = \\sum_{i=1}^{t} \\mathbb{1}_{\\{a_i > \\mu_i + \\theta \\sigma_i\\}}
    @f]

    where:
    - @f$a_i@f$ is mean activation at step @f$i@f$
    - @f$\\mu_i, \\sigma_i@f$ are running mean and standard deviation
    - @f$\\theta@f$ is the threshold multiplier (default 3.0)
    - @f$\\mathbb{1}_{\\{\\cdot\\}}@f$ is the indicator function

    Uses Welford's online algorithm for numerically stable variance:
    @f[
    \\mu_n = \\mu_{n-1} + \\frac{x_n - \\mu_{n-1}}{n}
    @f]
    @f[
    M_{2,n} = M_{2,n-1} + (x_n - \\mu_{n-1})(x_n - \\mu_n)
    @f]
    @f[
    \\sigma_n = \\sqrt{\\frac{M_{2,n}}{n}}
    @f]

    Counts cumulative "discovery events" when activations spike beyond normal range.
    """
    def __init__(self, threshold=3.0, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold
        self.history_mean, self.history_std, self.spike_counts = [], [], []
        self.mean, self.m2, self.n, self.total_spikes = 0.0, 0.0, 0, 0

    def clear(self):
        super().clear()
        self.history_mean, self.history_std, self.spike_counts = [], [], []
        self.mean, self.m2, self.n, self.total_spikes = 0.0, 0.0, 0, 0

    def get_extra_state(self):
        return {'history_mean': self.history_mean, 'history_std': self.history_std,
                'spike_counts': self.spike_counts, 'mean': self.mean, 'm2': self.m2,
                'n': self.n, 'total_spikes': self.total_spikes}

    def set_extra_state(self, state):
        self.history_mean = state.get('history_mean', [])
        self.history_std = state.get('history_std', [])
        self.spike_counts = state.get('spike_counts', [])
        self.mean, self.m2, self.n = state.get('mean', 0), state.get('m2', 0), state.get('n', 0)
        self.total_spikes = state.get('total_spikes', 0)

    def update(self, activations_numpy):
        val = np.mean(activations_numpy)
        self.n += 1
        # Welford's online algorithm for running mean and variance
        delta = val - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (val - self.mean)
        std = np.sqrt(self.m2 / self.n) if self.n > 1 else 1e-5

        # Detect spike (only after initial stabilization period)
        if self.n > 10 and val > self.mean + (self.threshold * std):
            self.total_spikes += 1

        self.current_step += 1
        self.step_counts.append(self.current_step)
        self.history_metrics.append(self.total_spikes)
        self.history_mean.append(self.mean)
        self.history_std.append(std)
        self.spike_counts.append(self.total_spikes)

    def plot(self):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
        ax1.plot(self.step_counts, self.history_mean, label="Mean Activation")
        m, s = np.array(self.history_mean), np.array(self.history_std)
        ax1.fill_between(self.step_counts, m - 3 * s, m + 3 * s, color='gray', alpha=0.2, label="3σ Band")
        ax1.set_title("Neuron Activation Stability")
        ax1.legend()
        ax2.plot(self.step_counts, self.spike_counts, color='red', label="Cumulative Spikes")
        ax2.set_title("Total Discovery Events")
        ax2.set_xlabel("Step")
        ax2.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, self.plot_filename))
        plt.show()


# ---------------------------------------------------------
# INTEGRATED TEST SUITE
# ---------------------------------------------------------
if __name__ == '__main__':
    metrics_list = [
        KnowledgeDensity(name="Knowledge Density"), ActionComplexity(name="Action Complexity"),
        WorldDiscovery(name="World Discover"), Empowerment(name="Empowerment"),
        LearningSpeed(name="Learning Speed"), SpikeFrequency(name="Spike Frequency")
    ]


    def run_sim(steps, mode="boring"):
        for _ in range(steps):
            w = np.zeros((10, 10)) if mode == "boring" else np.random.rand(10, 10)
            a = np.array([1]) if mode == "boring" else np.random.randint(0, 2, 1)
            v = np.array([42]) if mode == "boring" else np.random.randint(0, 100, 1)
            act = np.full(5, 0.1) if mode == "boring" else np.random.rand(5)
            metrics_list[0].update(w)
            metrics_list[1].update(a)
            metrics_list[2].update(v)
            metrics_list[3].update(a, v)
            metrics_list[4].update(v)
            metrics_list[5].update(act)


    print("--- Session 1: Boring Data ---")
    run_sim(300, "boring")
    for e, m in enumerate(metrics_list):
        m.plot_filename = f"m{e}session1_plot.png"  # Example of changing plot name
        m.plot()
        m.save_state()

    print("\n--- CLEARING HISTORY ---")
    for e, m in enumerate(metrics_list):
        m.clear()
        m.plot_filename = f"m{e}session2_plot.png"
        m.state_filename = f"{m.name}_session2.pkl"

    print("\n--- Session 2: Random Data ---")
    run_sim(300, "random")
    for m in metrics_list:
        m.plot()
        m.save_state()