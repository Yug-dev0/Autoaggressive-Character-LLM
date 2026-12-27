# Contributing

Contributions, bug fixes, and architectural experiments are welcome.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Checks

```bash
make test       # runs the pytest suite across all architectures and charlm
make benchmark  # runs a quick cross-architecture NLL & BPC benchmark
make sample     # samples names using the unified charlm CLI
```

## Code Organization

- Classic educational implementations live under `src/bigram/`, `src/mlp/`, `src/mlp_v2/`, `src/pytorch_inspired_ver/`, and `src/wave_net/`.
- Analytical first-principles backpropagation lives under `src/manual_backprop/`.
- The unified, modular PyTorch library and CLI live under `src/charlm/`.
- Tests live in `tests/` and must pass with `MPLBACKEND=Agg pytest -v`.

## Maintainer

- **Name:** Yug Patel
- **GitHub:** [@Yug-dev0](https://github.com/Yug-dev0)
- **Email:** [yug.dev04@gmail.com](mailto:yug.dev04@gmail.com)
