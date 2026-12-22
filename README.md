# The Forgetful Explorer: Can an AI Escape a Maze It Cannot Fully See?

A reinforcement-learning study of how memory affects navigation in mazes that the agent can only partly see.

Deep Learning module, ENSA Tétouan.

**Authors:** Merouane Ilyass, Louragli Mohamed Ali, Ibnsalah Dirar, Ouazzaba El Mehdi

## Overview

Each maze is an 11 × 11 perfect maze with a fixed start and a goal that changes between mazes. The agent sees only a 3 × 3, 5 × 5 or 7 × 7 window around itself and has 300 steps to reach the goal.

| Agent | Algorithm | Memory |
|-------|-----------|--------|
| Basic | PPO | Current observation only |
| Stack | PPO with frame stacking | Last 4 observations |
| LSTM | Recurrent PPO | Recurrent hidden state |

Each agent is trained for 500,000 timesteps at each view size with 3 seeds (27 runs) and tested on 100 mazes not used in training.

## Results

Success rate on the test mazes (mean ± standard deviation over 3 seeds):

| View | Basic | Stack | LSTM |
|------|-------|-------|------|
| 3 × 3 | 52.0 ± 1.7% | 55.7 ± 3.1% | 83.3 ± 4.2% |
| 5 × 5 | 60.7 ± 2.1% | 84.3 ± 3.1% | 88.0 ± 3.6% |
| 7 × 7 | 58.7 ± 3.2% | 79.0 ± 5.2% | 84.7 ± 2.5% |

Reference baselines (the same for every view size):

| Baseline | Success rate | Path efficiency | Revisit rate |
|----------|--------------|-----------------|--------------|
| Random agent | 30.0% | 0.11 | 0.40 |
| Wall follower | 100% | 0.90 | 0.05 |

The LSTM agent is the best of the three learned agents. The hand-coded wall follower beats all of them, using a rule that is guaranteed to work because these mazes have no loops.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run all commands from the project root.

```bash
# Tests
pytest tests/

# Quick end-to-end check
bash scripts/smoke_test.sh

# Train and evaluate one run
python src/train.py --config configs/exp_lstm_v3_seed0.yaml
python src/evaluate.py --config configs/exp_lstm_v3_seed0.yaml

# Full grid of 27 runs
bash scripts/run_grid.sh

# Random agent and wall follower
python scripts/run_baselines.py
```

After all evaluations, `src/analyze.py` produces the statistics and figures.

## Project structure

```
configs/    base.yaml and the 27 experiment files
src/        environment, agents, baselines, training, evaluation, analysis
scripts/    config generation, smoke test, pilot, grid and baseline runs
tests/      maze and environment tests
docs/       design document and report
results/    summary.csv, episodes.csv, baselines.csv
figures/    generated plots
runs/       models and training logs (not committed)
```

## Limitations

The study uses small mazes without loops, a fixed start, one training budget and three seeds per configuration. The results may not transfer to larger or different environments.