

# GAIMS

## Game-based AI Measurement System

A Python library for measuring how curiosity based AIs perform when running or training continuously on many games.

Uses stable-retro to play many games, has a custom import function to allow importing games that don't have scoring 
systems supported by stable-retro and which aren't needed to train or test curious AIs, and has 6 metrics to measure 
curios AI performance over time despite the lack of game based scoring mechanisms.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Metrics

### 1. Knowledge Density
Measures information density of model weights using compression.
```
K(t) = |C(W_t)| / |W_t|
```
Higher compressed size vs weight size indicates more learned patterns.

### 2. Action Complexity
Measures behavioral complexity via compression ratio of action history.
```
AC(t) = |C(A_{1:t})| / |A_{1:t}|
```
Lower ratio = repetitive behavior, higher = complex patterns.

### 3. World Discovery
Measures novelty in observations via cumulative compression size.
```
WD(t) = |C(O_{1:t})| / |O_{1:t}|
```
Increasing size indicates discovery of novel, incompressible patterns.

### 4. Empowerment
Measures mutual information between actions and observations.
```
E(t) = (|C(A_{1:t})| + |C(O_{1:t})| - |C(A_{1:t} ⊕ O_{1:t})|) / |O_{1:t}|
```
Approximates agent's influence on the environment.

### 5. Learning Speed
Measures rate of learning via compression changes in a sliding window.
```
LS(t) = (|C(O_{t-w:t})| / |O_{t-w:t}|) - (|C(O_{t-w-1:t-1})| / |O_{t-w-1:t-1}|)
```
Positive = new patterns, negative = pattern recognition.

### 6. Spike Frequency
Detects novelty via statistical outliers in neural activations.
```
SF(t) = Σ 1_{a_i > μ_i + θσ_i}
```
Counts "discovery events" when activations spike beyond normal range.

## Installation

### Local Development (Editable Install)

```bash
# Clone the repository
git clone https://github.com/simleek/gaims.git
cd curious-rl

# Install in editable mode
pip install -e .
```

### Direct from GitHub

```bash
# Install latest from main branch
pip install git+https://github.com/simleek/gaims.git
```

## Command-Line Tools

### Import ROMs for Retro Games

```bash
# Import ROMs from a directory
import-gaims ~/roms/snes ./custom_integrations
```

### Play Games (Human or AI)

```bash
# Launch interactive game selector
play-gaims

# With custom integrations
play-gaims --integrations ./custom_integrations
```

## License

MIT License - see LICENSE file for details.

## Citation

If you use this library in your research, please cite:

```bibtex
@software{gaims,
  author = {SimLeek},
  title = {GAIMS: Game-based AI Measurement System},
  year = {2026},
  url = {https://github.com/simleek/gaims}
}
```

## Support

- Issues: [GitHub Issues](https://github.com/yourusername/curious-rl/issues)
- Discussions: [GitHub Discussions](https://github.com/yourusername/curious-rl/discussions)