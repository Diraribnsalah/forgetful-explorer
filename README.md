<div align="center">

# The Forgetful Explorer
### *Can an AI Escape a Maze It Cannot Fully See?*

A reinforcement learning study investigating how **memory architectures** affect navigation performance in partially observable mazes.

*Deep Learning Module — ENSA Tétouan*

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4+-0081A5)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-PPO%20%26%20RecurrentPPO-blueviolet)](https://stable-baselines3.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://YOUR-APP-URL.streamlit.app)
[![Plotly](https://img.shields.io/badge/Visuals-Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

[Overview](#overview) • [Results](#results) • [Interactive Web App](#interactive-web-app) • [Quick Start](#quick-start) • [Reproducing Experiments](#reproducing-experiments) • [Limitations](#limitations--future-work)

</div>

---

## Overview

In real-world navigation, agents rarely observe the entire environment at once. **The Forgetful Explorer** isolates the role of memory by comparing three PPO-based agents on **11 × 11 perfect mazes** (acyclic, no loops) where each agent only sees a local window around its current position.

### Experimental Setup

| Parameter | Value |
|---|---|
| Maze geometry | 11 × 11 perfect maze (no loops) |
| Start / Goal | Fixed start position; goal varies across mazes |
| Local view sizes | 3 × 3, 5 × 5, and 7 × 7 centered on the agent |
| Step budget | 300 steps per episode |
| Training budget | 500,000 timesteps per run |
| Random seeds | 3 seeds per configuration (27 total runs, 54 saved checkpoints) |
| Evaluation split | 100 unseen test mazes (excluded from training) |

### Agents Compared

| Agent | Algorithm | Memory Mechanism | Intuition |
|---|---|---|---|
| **Basic** | PPO | None (current observation only) | Purely reactive; cannot remember visited corridors |
| **Stack** | PPO + Frame Stacking | Last 4 observations | Short-term rolling memory of recent steps |
| **LSTM** | Recurrent PPO | Recurrent hidden state | Longer-horizon latent memory of maze layout |

---

## Results

### Learned Agents on 100 Unseen Test Mazes
Mean success rate ± standard deviation across 3 seeds:

| View Size | Basic (PPO) | Stack (4 Frames) | LSTM (Recurrent PPO) |
|---|:---:|:---:|:---:|
| **3 × 3** | 52.0 ± 1.7% | 55.7 ± 3.1% | **83.3 ± 4.2%** |
| **5 × 5** | 60.7 ± 2.1% | 84.3 ± 3.1% | **88.0 ± 3.6%** |
| **7 × 7** | 58.7 ± 3.2% | 79.0 ± 5.2% | **84.7 ± 2.5%** |

### Reference Baselines
Constant across view sizes:

| Baseline | Success Rate | Path Efficiency |
|---|:---:|:---:|
| **Random agent** (seed 0) | 31% | 0.10 |
| **Wall follower** (hand-coded) | **100%** | **0.90** |

### Key Findings

- **Recurrent memory dominates under severe partial observability.** At a **3 × 3** view, LSTM outperforms Basic by **+31.3 percentage points** and Stack by **+27.6 percentage points**.
- **Short-term memory unlocks rapid gains with slightly wider vision.** Moving from 3 × 3 to 5 × 5 boosts Frame Stacking by **+28.6 percentage points** (55.7% → 84.3%), narrowing the gap to LSTM (88.0%) to just **3.7 percentage points**.
- **Larger local views slightly hurt performance at this budget.** Every learned agent peaks at 5 × 5 and dips at 7 × 7 (−2.0 pp Basic, −5.3 pp Stack, −3.3 pp LSTM), suggesting that higher observation dimensionality increases optimization difficulty for a fixed 500k-step budget.
- **Classical algorithms remain strong on perfect mazes.** Because these mazes contain no loops, the hand-coded wall follower is mathematically guaranteed to reach the exit, achieving a 100% solve rate and 0.90 path efficiency — setting a clear upper benchmark for learned policies.

<!-- Uncomment once you commit a summary chart or demo GIF:
<p align="center">
  <img src="figures/YOUR_RESULT_PLOT.png" alt="Success rate comparison across view sizes and memory architectures" width="85%" />
</p>
-->

---

## Interactive Web App

Explore the trained policies, race them side-by-side, and test your own spatial memory using the **Streamlit** dashboard.

- **Live Demo:** [`https://forgetful-explorer.streamlit.app/`](https://forgetful-explorer.streamlit.app/) *(hosted on Streamlit Community Cloud)*

### Features & Tabs

- **Race:** Watch Basic, Stack, LSTM, and the Wall Follower compete on the same unseen test maze across checkpoints (`Best` / `Final`), view sizes, and seeds.
- **Play:** Navigate a maze yourself under partial observability and compare your path and steps against the AI agents.
- **Results:** Interactive Plotly charts and visit heatmaps generated from the saved evaluation files (`results/`).
- **Leaderboard:** SQLite-backed score tracker comparing human runs and platform statistics.
- **About:** Task formulation, agent descriptions, and environment details.

### Run the Streamlit App Locally

```bash
streamlit run app.py
```

The dashboard loads the 54 trained model archives directly from `runs/models/*.zip` (best and final checkpoints for each of the 27 runs).

<details>
<summary><b>Legacy FastAPI Interface (if still in repo)</b></summary>

An earlier FastAPI single-page interface using `runs_export.zip` can be run with:

```bash
pip install -r requirements.txt -r app/requirements.txt
uvicorn app.server:app
```

Then open `http://127.0.0.1:8000`.
</details>

---

## Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/ilyassmerouane2005/forgetful-explorer.git](https://github.com/ilyassmerouane2005/forgetful-explorer.git)
cd forgetful-explorer

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the interactive dashboard
streamlit run app.py
```

---

## Reproducing Experiments

Run all commands from the project root:

```bash
# Run unit tests (maze generation & environment)
pytest tests/

# Quick end-to-end smoke test
bash scripts/smoke_test.sh

# Train and evaluate a single configuration
python src/train.py --config configs/exp_lstm_v3_seed0.yaml
python src/evaluate.py --config configs/exp_lstm_v3_seed0.yaml

# Run the full grid (27 experiments)
bash scripts/run_grid.sh

# Evaluate random and wall-follower baselines
python scripts/run_baselines.py

# Aggregate statistics and generate figures
python src/analyze.py
```

---

## Project Structure

```text
forgetful-explorer/
├── app.py              # Main Streamlit dashboard entry point
├── requirements.txt    # Runtime dependencies for app and training
├── ui/                 # Streamlit modules (arena, human play, results, leaderboard)
│   ├── engine.py
│   ├── race_adapter.py
│   ├── leaderboard.py
│   ├── tab_arena.py
│   ├── tab_human.py
│   └── tab_results.py
├── src/                # Environment, agents, baselines, training, evaluation, analysis
├── configs/            # base.yaml and the 27 experiment YAML configs
├── scripts/            # Config generation, smoke test, pilot, grid, and baseline scripts
├── tests/              # Maze and environment unit tests
├── results/            # summary.csv, episodes.csv, baselines.csv
├── figures/            # Generated evaluation plots
├── runs/
│   └── models/         # 54 trained checkpoints (.zip: best + final per run)
├── docs/               # Project design document
└── app/                # Earlier FastAPI web app (legacy)
```

---

## Limitations & Future Work

- **Perfect-maze assumption:** All mazes are acyclic (no loops), where the right/left-hand wall follower is guaranteed to succeed. Evaluating on **imperfect mazes with loops and islands** would break the simple heuristic and better highlight learned memory.
- **Fixed topology and start cell:** Training and testing are restricted to **11 × 11** mazes with a fixed start location. Generalization across varying maze sizes and randomized start/goal pairs remains untested.
- **Limited compute and seed count:** Each configuration uses **3 seeds** and **500k timesteps**; scaling the budget (especially for the 7 × 7 view) and increasing seed count would reduce variance and clarify the 7 × 7 performance dip.
- **Ephemeral cloud leaderboard:** On Streamlit Community Cloud, local SQLite storage (`results/leaderboard.db`) resets whenever the container restarts or sleeps. Migrating `ui/leaderboard.py` to a managed cloud database (e.g., Supabase, Neon, or Turso) would make scores persistent.
- **Future directions:** Testing Transformer/attention-based memory policies, adding explicit exploration bonuses (intrinsic curiosity), and expanding LSTM hidden-state wipe ablations to analyze how quickly agents recover after losing memory.

---

## Authors

Developed for the **Deep Learning** module at **ENSA Tétouan**:

- **Merouane Ilyass**
- **Louragli Mohamed Ali**
- **Ibnsalah Dirar**
- **Ouazzaba El Mehdi**

If you find this study useful, feel free to explore the live app and star the repository.
