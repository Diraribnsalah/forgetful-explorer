<div align="center">

# The Forgetful Explorer
### *Can an AI Escape a Maze It Cannot Fully See?*

A controlled reinforcement learning study evaluating how **memory architectures** impact navigation under partial observability.

*Deep Learning Module — **ENSA Tétouan***

<p>
  <a href="https://forgetful-explorer.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo" />
  </a>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  </a>
  <a href="https://gymnasium.farama.org/">
    <img src="https://img.shields.io/badge/Gymnasium-1.4+-0081A5?style=for-the-badge" alt="Gymnasium" />
  </a>
  <a href="https://stable-baselines3.readthedocs.io/">
    <img src="https://img.shields.io/badge/SB3-PPO%20%26%20RecurrentPPO-6F42C1?style=for-the-badge" alt="Stable-Baselines3" />
  </a>
  <a href="https://plotly.com/">
    <img src="https://img.shields.io/badge/Plotly-Visuals-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly" />
  </a>
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#experimental-design">Experimental Design</a> •
  <a href="#results--analysis">Results</a> •
  <a href="#interactive-web-app">Web App</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#reproducing-experiments">Reproduce</a> •
  <a href="#limitations--future-work">Limitations</a>
</p>

<br />

<img src="figures/demo.gif" alt="The Forgetful Explorer — Live side-by-side AI agent race on an unseen 11×11 maze" width="90%" />

<sub><em>Side-by-side race on an unseen 11 × 11 test maze: Basic PPO, 4-Frame Stack PPO, Recurrent PPO (LSTM), and the hand-coded Wall Follower.</em></sub>

</div>

---

## Overview

In real-world navigation, an agent rarely observes its full environment at once — making decision-making a **Partially Observable Markov Decision Process (POMDP)**. Without memory, distinct intersections look identical, causing purely reactive policies to loop or backtrack endlessly.

**The Forgetful Explorer** isolates the contribution of memory by benchmarking three PPO architectures on **11 × 11 perfect mazes** (acyclic, loop-free) across three levels of visual restriction (`3 × 3`, `5 × 5`, and `7 × 7` ego-centric windows).

> [!IMPORTANT]
> **Headline Result:** Under severe partial observability (`3 × 3` view), adding recurrent memory (**LSTM**) boosts test solve rate from **52.0% → 83.3%** (**+31.3 percentage points**), peaking at **88.0%** at `5 × 5`. However, on loop-free perfect mazes, a hand-coded **Wall Follower** still sets the ceiling at **100%** solve rate (`0.90` path efficiency).

---

## Experimental Design

### Environment & Training Protocol

| Specification | Configuration |
| :--- | :--- |
| **Maze Topology** | `11 × 11` perfect maze (single connected component, no loops) |
| **Start / Goal** | Fixed start cell; randomized goal location per maze |
| **Observation Window** | Ego-centric local crop: `3 × 3`, `5 × 5`, or `7 × 7` |
| **Episode Horizon** | `300` maximum steps per episode |
| **Training Budget** | `500,000` environment timesteps per run |
| **Statistical Rigor** | `3` random seeds per setting (`27` runs total, `54` saved checkpoints: best + final) |
| **Held-Out Evaluation** | `100` unseen test mazes strictly excluded from training |

### Agents & Memory Architectures

| Agent | Algorithm | Memory Mechanism | Behavioral Profile |
| :--- | :--- | :--- | :--- |
| **Basic** | `PPO` | None *(current frame only)* | Purely reactive; cannot distinguish previously visited corridors |
| **Stack** | `PPO + FrameStack` | Last `4` observations | Short-term rolling buffer capturing immediate trajectory history |
| **LSTM** | `RecurrentPPO` | Recurrent hidden state | Persistent latent representation of explored maze structure |
| **Random** *(Baseline)* | Uniform policy | None | Lower-bound reference (`seed 0`) |
| **Wall Follower** *(Baseline)* | Hand-coded rule | Implicit *(wall contact)* | Mathematically guaranteed to solve acyclic perfect mazes |

---

## Results & Analysis

### Learned Agents on 100 Unseen Test Mazes
Mean solve rate ± standard deviation across 3 random seeds:

| View Size | Basic (`PPO`) | Stack (`4 Frames`) | LSTM (`RecurrentPPO`) | Best Gain (`LSTM − Basic`) |
| :---: | :---: | :---: | :---: | :---: |
| **3 × 3** | 52.0 ± 1.7% | 55.7 ± 3.1% | **83.3 ± 4.2%** | **+31.3 pp** |
| **5 × 5** | 60.7 ± 2.1% | 84.3 ± 3.1% | **88.0 ± 3.6%** | **+27.3 pp** |
| **7 × 7** | 58.7 ± 3.2% | 79.0 ± 5.2% | **84.7 ± 2.5%** | **+26.0 pp** |

### Reference Baselines
Invariant across observation window sizes:

| Baseline | Solve Rate | Path Efficiency |
| :--- | :---: | :---: |
| **Random Agent** *(seed 0)* | 31.0% | 0.10 |
| **Wall Follower** *(hand-coded)* | **100.0%** | **0.90** |

### Key Takeaways

1. **Recurrent memory dominates under severe partial observability.** At `3 × 3`, **LSTM** outperforms **Basic** by **+31.3 pp** and **Stack** by **+27.6 pp**, proving that 4-step frame stacking is too short to resolve dead-end backtracking when vision is tightly constrained.
2. **Wider vision rapidly unlocks short-term memory.** Expanding the window from `3 × 3` to `5 × 5` lifts **Frame Stacking** by **+28.6 pp** (`55.7% → 84.3%`), closing the gap to **LSTM** (`88.0%`) to just **3.7 pp**.
3. **Larger observations are not monotonically better at a fixed compute budget.** All three learned agents peak at `5 × 5` and dip at `7 × 7` (`−2.0 pp` Basic, `−5.3 pp` Stack, `−3.3 pp` LSTM), indicating higher sample complexity from larger input dimensionality under a fixed `500k`-step budget.
4. **Domain structure favors classical heuristics on perfect mazes.** Because acyclic mazes guarantee wall-following convergence, the classical baseline achieves `100%` solve rate and `0.90` path efficiency — providing a transparent benchmark for where learned policies still fall short.

---

## Interactive Web App

Test every trained checkpoint directly in your browser using the deployed **Streamlit** dashboard:

**Launch Live App:** [**`https://forgetful-explorer.streamlit.app/`**](https://forgetful-explorer.streamlit.app/)

| Tab | What You Can Do |
| :--- | :--- |
| **Race** | Run Basic, Stack, LSTM, and the Wall Follower side-by-side on any unseen test maze across view sizes, seeds, and `Best` / `Final` checkpoints. |
| **Play** | Navigate a partially observable maze yourself with the same restricted field of view and benchmark your steps against the AI agents. |
| **Results** | Explore interactive Plotly performance charts and state-visitation heatmaps loaded directly from `results/`. |
| **Leaderboard** | Compare human playthroughs and aggregate stats via an embedded SQLite tracker. |
| **About** | Review the POMDP problem statement, environment rules, and architecture summaries. |

---

## Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/ilyassmerouane2005/forgetful-explorer.git](https://github.com/ilyassmerouane2005/forgetful-explorer.git)
cd forgetful-explorer

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the interactive dashboard locally
streamlit run app.py
```

The app automatically loads all **54 trained checkpoints** (`runs/models/*.zip` — best and final models for each of the 27 runs).

---

## Reproducing Experiments

Run all commands from the project root directory:

```bash
# Run unit tests (maze generation & Gymnasium environment)
pytest tests/

# Quick end-to-end pipeline verification
bash scripts/smoke_test.sh

# Train and evaluate a single configuration
python src/train.py --config configs/exp_lstm_v3_seed0.yaml
python src/evaluate.py --config configs/exp_lstm_v3_seed0.yaml
```

<details>
<summary><b>Full 27-Run Grid, Baselines & Statistical Analysis</b></summary>

```bash
# Execute the full 3 agents × 3 views × 3 seeds experiment grid
bash scripts/run_grid.sh

# Evaluate random and wall-follower baselines
python scripts/run_baselines.py

# Aggregate CSV metrics and regenerate evaluation figures
python src/analyze.py
```

</details>

---

## Project Structure

```text
forgetful-explorer/
├── app.py                  # Main Streamlit dashboard entry point
├── requirements.txt        # Python dependencies for dashboard & training
├── ui/                     # Interactive frontend modules
│   ├── engine.py           # Environment stepping & checkpoint loader
│   ├── race_adapter.py     # Multi-agent synchronized race runner
│   ├── leaderboard.py      # SQLite score persistence layer
│   ├── tab_arena.py        # Race tab UI
│   ├── tab_human.py        # Human Play tab UI
│   └── tab_results.py      # Plotly charts & visitation heatmaps
├── src/                    # Core RL pipeline (env, agents, baselines, train, eval, analyze)
├── configs/                # base.yaml + 27 experiment YAML configurations
├── scripts/                # Config generation, smoke test, pilot, grid & baseline runners
├── tests/                  # Unit tests for maze generation and environment invariants
├── results/                # Evaluation outputs (summary.csv, episodes.csv, baselines.csv)
├── figures/                # Evaluation plots and demo.gif
├── runs/
│   └── models/             # 54 trained model checkpoints (.zip: best + final per run)
└── docs/                   # Project design documentation
```

---

## Limitations & Future Work

- **Acyclic (perfect) maze assumption:** Because all mazes lack loops and disconnected islands, the wall follower is mathematically guaranteed to succeed. Introducing **imperfect mazes with cycles and islands** would break the heuristic and better separate learned memory policies.
- **Fixed grid size & start location:** Experiments are confined to `11 × 11` mazes with a fixed starting cell. Zero-shot generalization across larger grids (`15 × 15`, `21 × 21`) and fully randomized start/goal pairs remains open.
- **Compute budget & seed variance:** Each configuration uses `3` seeds and `500k` timesteps; increasing both would tighten confidence intervals and test whether the `7 × 7` dip disappears with longer training.
- **Next research directions:** Benchmarking **Transformer / attention-based memory** policies, adding **intrinsic curiosity / exploration bonuses**, and running systematic **LSTM hidden-state wipe ablations** to measure post-amnesia recovery dynamics.

> [!NOTE]
> **Cloud Leaderboard Persistence:** On Streamlit Community Cloud, local SQLite storage (`results/leaderboard.db`) is ephemeral and resets when the container sleeps or restarts. Migrating `ui/leaderboard.py` to a managed cloud database (e.g., Supabase, Neon, or Turso) is recommended for long-term persistence.

---

## Authors

Developed for the **Deep Learning** module at **ENSA Tétouan**:

| Author | Affiliation |
| :--- | :--- |
| **Merouane Ilyass** | ENSA Tétouan |
| **Louragli Mohamed Ali** | ENSA Tétouan |
| **Ibnsalah Dirar** | ENSA Tétouan |
| **Ouazzaba El Mehdi** | ENSA Tétouan |

---

<div align="center">
<sub>If you found this study or interactive arena useful, consider starring the repository and trying to beat the LSTM agent in the <a href="https://forgetful-explorer.streamlit.app/">live demo</a>.</sub>
</div>
