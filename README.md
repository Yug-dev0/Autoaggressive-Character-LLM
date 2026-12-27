<div align="center">

# Autoregressive Character-Level Language Modeling

**From Bigram Tables and Bengio-Style MLPs to Manual Backpropagation and Hierarchical WaveNet in PyTorch**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-32%2C033%20Names-10B981)](data/names.txt)
[![Architectures](https://img.shields.io/badge/Architectures-7%20Implementations-6366F1)](src/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Project Overview

This repository explores **autoregressive character-level language modeling** in PyTorch, progressing step by step from foundational probabilistic baselines to deep hierarchical architectures and a causal Transformer trained on [32,033 names](data/names.txt) (`27`-character vocabulary: `a`–`z` plus `.` as the start/end boundary token).

Given the previous $k$ characters as context, each model predicts a probability distribution over the next character and samples one character at a time to generate new, realistic name-like words. Alongside the step-by-step scripts (`src/bigram` through `src/wave_net`), the project includes an **explicit analytical backpropagation implementation** without `loss.backward()` (`src/manual_backprop`), a **unified `charlm` library** (`src/charlm`) featuring a **Causal Transformer**, cosine LR scheduling, checkpointing, top-$k$ / prompt-conditioned sampling, diagnostics, and an automated `pytest` + GitHub Actions CI suite.

---

## Benchmark & Loss Progression

All models were trained and evaluated on [data/names.txt](data/names.txt) using Negative Log-Likelihood (Cross-Entropy) loss:

<div align="center">
  <img src="images/model_benchmark.png" alt="Architecture Benchmark: Cross-Entropy Loss Progression" width="90%">
</div>

| Architecture | Source | Context | Steps / Epochs | Train Loss | Val Loss | Key Characteristics |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline MLP** | [`src/mlp`](src/mlp/main.py) | 3 chars | 200,000 steps | `2.6715` *(step 190k)* | `2.6913` *(step 190k)* | 10-D embeddings, 200 hidden `tanh` units, Adam, unscaled random init (`Test: 2.7639`) |
| **Bigram Model** | [`src/bigram`](src/bigram/main.py) | 1 char | 100 epochs | `2.4919` *(epoch 90)* | — | $27 \times 27$ weight matrix trained on full dataset with L2 regularization |
| **Modular Deep MLP** | [`src/pytorch_inspired_ver`](src/pytorch_inspired_ver/main.py) | 3 chars | 1,001 steps *(demo)* | `2.4029` | `2.4085` | 6-layer modular `Linear` + `BatchNorm1d` + `Tanh` (`Test: 2.4030`) |
| **MLP v2 (Kaiming + BN)** | [`src/mlp_v2`](src/mlp_v2/main.py) | 3 chars | 200,000 steps | `2.0771` | `2.0636` | Kaiming-scaled `W1`, `0.01`-scaled output weights, manual BatchNorm1d |
| **Hierarchical WaveNet** | [`src/wave_net`](src/wave_net/main.py) | 8 chars | 200,000 steps | **`1.7653`** | **`1.9915`** | 24-D embeddings, `FlattenConsecutive(2)` tree ($8 \to 4 \to 2 \to 1$), 3D/2D BatchNorm |

---

## Architectures & Visual Walkthrough

### 1. Bigram Character-Level Language Model ([`src/bigram`](src/bigram/))
Models next-character probability $P(c_t \mid c_{t-1})$ using only the single preceding character. Both a count-based probability matrix and an equivalent single-layer neural network ($27 \times 27$ weight matrix $W$ with one-hot inputs) are explored.

<p align="center">
  <img src="images/bigram.png" alt="Bigram State Transition Graph" width="44%">
  &nbsp;&nbsp;
  <img src="images/bigram_heatmap.png" alt="Character Bigram Frequency Matrix" width="50%">
</p>
<p align="center"><em>Left: Bigram transition probability graph. Right: Empirical 27&times;27 character bigram frequency matrix computed from the 32,033-name dataset.</em></p>

---

### 2. Bengio-Style MLP & Learned Character Embeddings ([`src/mlp`](src/mlp/))
Inspired by [Bengio et al. (2003)](images/bengio.png), `MLPLanguageModel` extends the context window to 3 characters (`BLOCK_SIZE = 3`), maps each token into a dense 10-D embedding space (`EMBEDDING_DIM = 10`), and passes the concatenated 30-D vector through a 200-unit `tanh` hidden layer.

- Visualizing the learned embedding space in 2D reveals clear clustering—for example, vowels (`a`, `e`, `i`, `o`, `u`, `y`) naturally group together in the lower-left region while special tokens and consonants separate meaningfully.
- Without weight scaling or normalization, unscaled random initialization causes high initial loss (`~20.74`) and noisy updates until learning-rate decay (`0.1 -> 0.01` at step 100k).

<p align="center">
  <img src="images/bengio.png" alt="Bengio et al. Neural Language Model Architecture" width="48%">
  &nbsp;&nbsp;
  <img src="images/embed2.png" alt="2D Visualization of Learned Character Embeddings" width="48%">
</p>
<p align="center"><em>Left: Neural language model architecture (Bengio et al., 2003). Right: 2D projection of learned character embeddings showing vowel clustering.</em></p>

<div align="center">
  <img src="src/mlp/Loss%20plot.png" alt="Baseline MLP Training and Validation Loss" width="80%">
  <br>
  <em>Baseline MLP training curve showing high-variance unscaled initialization before LR decay at step 100,000.</em>
</div>

---

### 3. Weight Management, Batch Normalization & Diagnostics ([`src/mlp_v2`](src/mlp_v2/) & [`src/pytorch_inspired_ver`](src/pytorch_inspired_ver/))
To stabilize deep `tanh` networks and prevent vanishing/exploding gradients:
- **`src/mlp_v2` (`NameGeneratorMLP`)** introduces Kaiming-style scaling (`(5/3) / sqrt(fan_in)`), small output layer initialization (`0.01 * W2`, `0 * b2`) to avoid "hockey-stick" softmax confidence spikes at initialization, and manual `BatchNorm1d`—cutting validation loss from **`2.6913`** down to **`2.0636`**.
- **`src/pytorch_inspired_ver` (`NameGenerator`)** refactors layers into reusable PyTorch-like modules (`Linear`, `BatchNorm1d`, `Tanh`) stacked 6 layers deep, with diagnostic plots verifying healthy activation distributions (non-saturated `tanh`) and balanced gradient magnitudes across depth.

<div align="center">
  <img src="images/acti.png" alt="Tanh Activation Distribution Across Layers" width="88%">
  <br>
  <img src="images/gra.png" alt="Gradient Distribution Across Layers" width="88%">
  <br>
  <em>Diagnostic distributions across layers 2, 5, 8, 11, and 14 confirming non-saturated activations (top) and well-behaved gradients (bottom).</em>
</div>

<div align="center">
  <img src="src/pytorch_inspired_ver/train%20loss.png" alt="Modular Deep MLP Demo Training Loss" width="75%">
  <br>
  <em>Modular Deep MLP (<code>src/pytorch_inspired_ver</code>) training loss during the 1,001-step demonstration run.</em>
</div>

---

### 4. Hierarchical WaveNet Architecture ([`src/wave_net`](src/wave_net/))
Inspired by DeepMind's 2016 WaveNet paper, `NameGeneratorModel` expands the context window to **8 characters** (`block_size = 8`, `n_embd = 24`, `n_hidden = 128`). Instead of crushing all 8 embeddings into a single flat linear layer, a custom `FlattenConsecutive(2)` layer progressively merges pairs of adjacent timesteps in a binary-tree hierarchy ($8 \to 4 \to 2 \to 1$), supported by a generalized 2D/3D `BatchNorm1d`.

<p align="center">
  <img src="images/wavenet.png" alt="WaveNet Dilated Causal Architecture" width="54%">
  &nbsp;&nbsp;
  <img src="src/wave_net/loss_plot.png" alt="WaveNet Training Log Loss Curve" width="42%">
</p>
<p align="center"><em>Left: Hierarchical WaveNet receptive-field expansion (van den Oord et al., 2016). Right: WaveNet log-loss curve over 200,000 steps (LR decay at step 150,000).</em></p>

---

### 5. Analytical Manual Backpropagation ([`src/manual_backprop`](src/manual_backprop/))
Bridges the manual-gradient notebook with runnable Python modules (`ManualMLPBatchNorm`, `grad_check.py`): computes exact analytical gradients through Cross-Entropy, output Linear, `tanh`, BatchNorm1d (with Bessel's correction), hidden Linear, and Embedding scatter-add without calling `loss.backward()`, verified against PyTorch `autograd` within `~1e-8` max absolute difference.

---

### 6. Unified `charlm` Package & Causal Transformer ([`src/charlm`](src/charlm/))
Provides a clean, composable `torch.nn.Module` library with a shared vocabulary (`CharVocab`), deterministic splits (`DataSplits`), model registry (`bigram`, `mlp`, `deep_mlp`, `wavenet`, `transformer`), multi-head `CausalSelfAttention` decoder, cosine/step LR scheduling with gradient clipping & early stopping, checkpoint serialization, top-$k$ & prompt-conditioned sampling, NLL / perplexity / bits-per-character (BPC) metrics, and a cross-architecture benchmark runner.

---

## Sample Generated Names

Comparison of names sampled autoregressively from each trained model:

| Model | Generated Samples |
| :--- | :--- |
| **Bigram** | `cexze`, `konimittain`, `moliellavo`, `llayn`, `teda` |
| **Baseline MLP** | `btorah`, `kahly`, `kalala`, `keonie`, `aarie` |
| **Modular Deep MLP** *(1k steps)* | `emah`, `owen`, `zaidan`, `jennellah`, `marze` |
| **WaveNet (`T = 0.7`)** | `thamiza`, `jaylin`, `alicia`, `antonia`, `janiyah`, `damini` |
| **WaveNet (`T = 1.0`)** | `anvi`, `grace`, `naseem`, `riyan`, `angelise`, `mayden` |
| **WaveNet (`T = 1.5`)** | `mickelakus`, `viraj`, `zach`, `clarlynne`, `gwen`, `valyla` |

---

## Interactive Notebooks

| Notebook | Focus | Colab |
| :--- | :--- | :---: |
| [Bigram Language Model](notebooks/bigram_character_level_language_model.ipynb) | Count-based bigram matrix, neural bigram training, sampling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yug-dev0/Autoaggressive-Character-LLM/blob/main/notebooks/bigram_character_level_language_model.ipynb) |
| [MLP Language Model](notebooks/mlp_character_level_language_model.ipynb) | Embeddings, context windows, 2D embedding plots, generation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yug-dev0/Autoaggressive-Character-LLM/blob/main/notebooks/mlp_character_level_language_model.ipynb) |
| [Weight Management & BatchNorm](notebooks/Exploring_more_about_MLP_Weight_Management_Batch_Normalization_Diagnostic_Techniques.ipynb) | Kaiming init, BatchNorm, activation & gradient diagnostics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yug-dev0/Autoaggressive-Character-LLM/blob/main/notebooks/Exploring_more_about_MLP_Weight_Management_Batch_Normalization_Diagnostic_Techniques.ipynb) |
| [Backpropagation Under the Hood](notebooks/Backpropagation_Under_the_Hood_Hardcoding_and_Gradient_Calculation_ipynb.ipynb) | Manual gradient derivation & verification without `loss.backward()` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yug-dev0/Autoaggressive-Character-LLM/blob/main/notebooks/Backpropagation_Under_the_Hood_Hardcoding_and_Gradient_Calculation_ipynb.ipynb) |
| [WaveNet Architecture](notebooks/Wavenet_Architecture_Implementation.ipynb) | `FlattenConsecutive`, 3D `BatchNorm1d`, hierarchical sequence modeling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yug-dev0/Autoaggressive-Character-LLM/blob/main/notebooks/Wavenet_Architecture_Implementation.ipynb) |

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml       # GitHub Actions lint, pytest, and smoke benchmark CI
├── data/
│   └── names.txt                  # Training corpus (32,033 names)
├── images/                        # Architecture diagrams, diagnostics, heatmaps & benchmarks
├── notebooks/                     # 5 step-by-step Jupyter / Colab notebooks
├── scripts/
│   └── generate_plots.py          # Headless benchmark chart generator
├── src/                           # Python implementations & unified charlm library
│   ├── bigram/                    # 1-character bigram neural model
│   ├── charlm/                    # Unified library: Transformer, registry, Trainer, CLI, benchmark
│   ├── manual_backprop/           # Analytical backprop (no loss.backward()) + autograd parity check
│   ├── mlp/                       # Baseline 3-char MLP (Bengio et al.)
│   ├── mlp_v2/                    # MLP with Kaiming init & eval-safe BatchNorm
│   ├── pytorch_inspired_ver/      # Modular Linear/BatchNorm1d/Tanh deep MLP
│   └── wave_net/                  # 8-char hierarchical WaveNet model
├── tests/                         # Unit, gradient-parity, CLI, and hygiene pytest suite
├── CONTRIBUTING.md
├── LICENSE                        # MIT License (Yug Patel)
├── Makefile                       # Convenience targets: test, benchmark, train, sample
├── pyproject.toml                 # Package & pytest/ruff configuration
├── requirements.txt               # Project dependencies (torch, matplotlib, numpy, jupyter, pytest)
└── README.md
```

---

## Quickstart & Execution

1. **Clone the repository**
   ```bash
   git clone https://github.com/Yug-dev0/Autoaggressive-Character-LLM.git
   cd Autoaggressive-Character-LLM
   ```

2. **Create a virtual environment & install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # On Windows: .venv\Scripts\activate
   pip install -e ".[dev]"        # Or: pip install -r requirements.txt
   ```

3. **Run the unified `charlm` CLI or cross-architecture benchmark**
   ```bash
   # Inspect corpus & registered models
   PYTHONPATH=src python -m charlm.cli info

   # Train any registered model (bigram | mlp | deep_mlp | wavenet | transformer) & save checkpoint
   PYTHONPATH=src python -m charlm.cli train --model transformer --steps 2000 --save checkpoints/tx.pt

   # Sample names from a saved checkpoint with temperature and top-k
   PYTHONPATH=src python -m charlm.cli sample --checkpoint checkpoints/tx.pt --prompt "ar" --top-k 10 --num-names 10

   # Benchmark all architectures under matched settings
   PYTHONPATH=src python -m charlm.benchmark --steps 1000

   # Verify manual analytical backpropagation against autograd
   PYTHONPATH=src python -m manual_backprop.main --verify-grads
   ```

4. **Run any standalone chapter script or the test suite**
   ```bash
   # Standalone scripts support --steps and --no-plot
   MPLBACKEND=Agg python src/wave_net/main.py --steps 1000 --no-plot

   # Run the automated test suite
   MPLBACKEND=Agg pytest -v
   ```

---

## Author & License

- **Name:** Yug Patel
- **GitHub:** [Yug-dev0](https://github.com/Yug-dev0)
- **Email:** yug.dev04@gmail.com
- **License:** [MIT License](LICENSE)

## Acknowledgments

- Built and maintained by **Yug Patel** (`@Yug-dev0`).
- Architectural references: *A Neural Probabilistic Language Model* (Bengio et al., 2003) and *WaveNet: A Generative Model for Raw Audio* (van den Oord et al., 2016).
