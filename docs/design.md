# 1. Goal and Research Question

## 1.1 Project Overview

**The Forgetful Explorer — Can an AI Escape a Maze It Cannot Fully See?**

The goal of this project is to investigate how memory affects the ability of reinforcement-learning agents to navigate partially observable environments.

We will create a maze environment in which an agent must find the exit without being able to see the entire maze. At each step, the agent can only observe a limited local area around its current position (**3 × 3**, **5 × 5**, or **7 × 7** cells, depending on the experiment condition). This means that important information about previously visited areas is no longer directly visible once the agent moves away.

We will train and compare three types of reinforcement-learning agents:

- **Basic Agent (PPO):** Makes decisions using only its current observation, without an explicit memory of previous observations.
- **Stack Agent (PPO + Frame Stacking):** Receives several consecutive observations, allowing it to use recent visual information when making decisions.
- **LSTM Agent (Recurrent PPO):** Uses recurrent memory to retain information from previous steps and potentially learn how to use past experience.

We will test these three agents across three field-of-view sizes (**3 × 3**, **5 × 5**, and **7 × 7**) and three random seeds (**27 runs in total**) to investigate how their performance, exploration behavior, and consistency change across architectures and visibility levels.

The project will focus not only on whether an agent successfully escapes the maze, but also on how it explores and navigates the environment.

## 1.2 Main Goal

The main goal is to determine whether and how memory improves an agent's ability to navigate partially observable mazes across different levels of visibility.

In particular, we want to understand:

- Whether agents with memory achieve higher success rates than agents relying only on current observations.
- Whether memory helps agents find shorter and more efficient paths.
- Whether agents with different memory mechanisms develop different exploration behaviors.
- How the usefulness of memory changes as the agent's field of view expands from 3 × 3 to 5 × 5 and 7 × 7.

## 1.3 Research Question

**Main Research Question:**

How does memory affect the performance and exploration behavior of reinforcement-learning agents navigating randomly generated mazes under different levels of partial observability?

## 1.4 Sub-Research Questions

To investigate the main question, we will address four sub-questions:

1. **Performance:** Do agents with memory achieve better success rates and navigation efficiency than an agent without explicit memory?
2. **Memory Mechanism:** How do frame stacking and recurrent memory (LSTM) differ in their ability to solve partially observable mazes?
3. **Exploration Behavior:** How does memory influence the way agents explore the maze, revisit previously visited locations, and discover the exit?
4. **Field of View:** How does changing the observation window (3 × 3, 5 × 5, 7 × 7) affect the performance gap between memoryless and memory-based agents?

## 1.5 Research Hypotheses

We propose the following hypotheses to guide our experiments:

- **H1:** Agents with memory will generally perform better than the basic agent in partially observable mazes.
- **H2:** The LSTM agent may develop more effective long-term navigation strategies than the frame-stacking agent.
- **H3:** Agents with memory may revisit fewer previously explored locations and explore the maze more efficiently.
- **H4:** The performance advantage of memory-based agents over the basic agent will be largest under the strictest visibility (3 × 3) and narrow as the field of view increases (5 × 5 and 7 × 7).

These are hypotheses, not predetermined results. The experiments will determine whether the evidence supports them.

## 1.6 Expected Contribution

This project aims to provide a controlled experimental comparison of different memory mechanisms in reinforcement-learning agents operating under partial observability.

By controlling the maze environment, testing three field-of-view sizes (3 × 3, 5 × 5, and 7 × 7), and repeating each configuration across three random seeds (27 runs total), we will investigate the relationship between visibility, memory, navigation performance, and exploration behavior.

The final results will help us understand when memory is most useful for an agent that cannot fully observe its environment.

# 2. Environment

## 2.1 Environment Overview

The project uses a custom grid-based maze environment designed to study navigation under partial observability.

Each maze is represented as a two-dimensional grid of **15 × 15 cells**, containing:

- **Walls:** Obstacles that block movement.
- **Empty cells:** Walkable spaces through which the agent can move.
- **Start position:** The initial location of the agent.
- **Goal position:** The exit that the agent must reach.

The agent starts at a predefined starting position and must navigate through the maze to reach the goal.

The environment is designed so that the agent cannot directly access the complete maze layout during an episode. The maze generator, however, has access to the complete layout to generate valid mazes and calculate their shortest paths.

## 2.2 Maze Generation

Mazes are generated randomly using the **Recursive Backtracking algorithm (Depth-First Search)**.

Each maze is generated using a random seed. A seed determines the maze layout, allowing the same maze to be reproduced when the same seed and generation settings are used.

The maze generator must guarantee that:

- Every generated maze has exactly one starting position.
- Every generated maze has exactly one goal position.
- The starting position and goal are connected.
- At least one valid path exists between the start and the goal.
- The maze layout is reproducible using its seed.

The Recursive Backtracking algorithm generates perfect mazes, meaning that every walkable cell is connected and there is exactly one unique path between any two walkable cells.

The generator also calculates the shortest possible path from the start to the goal. This path serves as a reference when evaluating the agent's navigation efficiency.

## 2.3 Grid Structure and Movement

The maze is represented as a 15 × 15 two-dimensional grid.

Each cell represents either a wall or a walkable space, with separate information identifying the starting position and goal.

The agent can perform four discrete actions:

| Action | Movement |
|---|---|
| 0 | Move Up |
| 1 | Move Down |
| 2 | Move Left |
| 3 | Move Right |

The environment applies the following movement rules:

- The agent can move only one cell per action.
- The agent cannot move through walls.
- If the agent attempts to move into a wall, it stays in its current cell.
- The agent reaches the goal when it enters the goal cell.

## 2.4 Episode Definition

An episode represents one attempt by the agent to escape a maze.

Each episode follows these steps:

1. The environment generates or selects a maze.
2. The agent is placed at the starting position.
3. The agent receives its initial observation.
4. The agent repeatedly selects an action.
5. The environment updates its position and returns the next observation, reward, and episode status.
6. The episode ends when the agent reaches the goal or reaches the maximum allowed number of steps.

The maximum episode length is **300 steps**. This limit prevents agents from spending unlimited time exploring the maze.

The environment provides two main functions:

- `reset()`: Initializes a new episode and returns the initial observation.
- `step(action)`: Applies an action and returns the next observation, reward, termination status, and additional information.

## 2.5 Episode Termination

An episode terminates under two conditions:

**Successful termination:**

The agent reaches the goal position.

**Time-limit termination:**

The agent reaches the maximum of 300 steps without reaching the goal.

The environment records whether the episode ended successfully or because the step limit was reached.

## 2.6 Environment Reproducibility

To ensure fair comparisons between agents, the environment uses controlled random seeds.

The same maze-generation seed and environment settings must produce the same maze layout.

Training, validation, and test mazes will be generated using separate seed sets to prevent overlap between training and evaluation environments.

This allows us to evaluate whether agents can generalize their learned navigation strategies to previously unseen mazes.

By keeping the maze dimensions, generation algorithm, movement rules, and episode limit consistent across experiments, we ensure that differences in agent performance can be investigated under controlled conditions.

# 3. Observation

## 3.1 Partial Observability

The environment is partially observable, meaning that the agent cannot see the complete 15 × 15 maze.

Instead, the agent receives a limited view of its surroundings based on its current position.

The agent can only observe a local area around itself. As it moves through the maze, the observed area changes according to its new position.

This creates a navigation challenge because the agent may need information about previously visited locations that are no longer visible.

The complete maze layout is available to the environment but is never directly provided to the agent.

## 3.2 Field of View

The project evaluates **three controlled field-of-view sizes**: **3 × 3**, **5 × 5**, and **7 × 7** cells.

| View Size | Vision Radius | Visible Range Around Agent | Max Visible Cells | Partial Observability Level |
|---|---:|---|---:|---|
| **3 × 3** | 1 cell | 1 cell up, down, left, right | 9 | High (strictest) |
| **5 × 5** | 2 cells | 2 cells up, down, left, right | 25 | Medium |
| **7 × 7** | 3 cells | 3 cells up, down, left, right | 49 | Low (widest local view) |

In all three conditions:

- The agent is always positioned at the center of its observation window.
- The observation window moves with the agent as it navigates the maze.
- Within any single training or evaluation run, the field-of-view size remains fixed.

## 3.3 Observation Representation

The local observation is represented as a two-dimensional numerical grid of size `V × V` (where `V` is 3, 5, or 7).

Each cell is encoded using the following values:

| Value | Meaning |
|---|---|
| 0 | Empty cell |
| 1 | Wall |
| 2 | Goal |
| 3 | Agent's current position |

Cells outside the maze boundaries are treated as walls.

However, these boundary cells are only revealed when they enter the agent's field of view. The agent does not receive information about unseen maze boundaries.

The observation is converted into a numerical array that can be processed by the reinforcement-learning agent.

The observation contains only information available within the current field of view. It does not contain the complete maze layout or a map of previously visited locations.

## 3.4 Observation Updates

At the beginning of each episode, the agent receives an observation centered on its starting position.

After every action:

1. The environment updates the agent's position according to the movement rules.
2. A new `V × V` observation window (3 × 3, 5 × 5, or 7 × 7) is extracted around the agent's updated position.
3. Cells outside the maze boundaries are represented as walls if they fall inside the observation window.
4. The new observation is returned to the agent.
5. The agent selects its next action using the information available to it.

The observation is updated at every step, allowing the agent to discover new parts of the maze as it moves.

## 3.5 Observation and Memory

For any given field-of-view condition (3 × 3, 5 × 5, or 7 × 7), all three agents receive the exact same local observation at each step. However, they differ in how they use information from previous steps.

**Basic Agent (PPO):**

Receives only the current observation when selecting an action. It has no explicit mechanism for retaining previous observations.

**Stack Agent (PPO + Frame Stacking):**

Receives a stack of consecutive observations. This allows it to use recent visual history when selecting an action.

**LSTM Agent (Recurrent PPO):**

Receives the current observation and maintains a recurrent hidden state that can carry information from previous steps.

These differences allow us to investigate how different memory mechanisms affect navigation across increasing levels of visibility.

## 3.6 Observation Limitations

To preserve the partial-observability challenge:

- The agent cannot access the complete maze grid.
- The agent cannot directly access the shortest path calculated by the maze generator.
- The agent cannot directly access the positions of walls or empty cells outside its current field of view.
- The agent does not receive a complete map of previously visited locations.
- Maze boundaries are only revealed when they enter the current field of view.
- The agent must learn to navigate using its current observation and, depending on its architecture, information retained from previous steps.

The maze generator and environment may use the complete maze internally for generation, movement validation, and evaluation. This information must never be exposed directly to the agent.

# 4. Reward Function

The reward function encourages the agent to reach the goal efficiently while discouraging unnecessary actions and collisions.

## 4.1 Reward Values

| Event | Reward |
|---|---:|
| Reaching the goal | +100 |
| Every action taken | -0.01 |
| Hitting a wall | -0.1 additional |
| Reaching the time limit without reaching the goal | -10 |
| Revisiting a previously visited cell | 0 (no penalty) |

## 4.2 Reward Rules

- **Goal reward:** The agent receives +100 when it successfully reaches the goal. This reward is given once per episode.
- **Step penalty:** The agent receives -0.01 for every action, encouraging shorter and more efficient paths.
- **Wall collision penalty:** If the agent attempts to move into a wall, it receives an additional -0.1 penalty. The agent remains in its current position.
- **Timeout penalty:** If the agent reaches the maximum episode length of 300 steps without reaching the goal, it receives -10 when the episode terminates.
- **Revisiting cells:** The environment does not penalize the agent for returning to previously visited cells.

## 4.3 Fair Comparison Between Agents

All three agents use exactly the same reward function across all three field-of-view conditions.

The environment does not provide a revisit penalty or any explicit visited-cell information. This is important because the experiment aims to investigate whether memory helps agents remember explored areas and avoid unnecessary revisits through their own observations and internal memory.

The reward function therefore provides the same learning objective to all agents without directly giving them an advantage based on memory.

## 4.4 Reward Function Summary

The main objective is to reach the goal while minimizing unnecessary actions and wall collisions. Successful completion is strongly rewarded, while inefficient behavior and failure to reach the goal within the time limit are penalized.

# 5. Train, Validation, and Test Split

To evaluate whether agents learn general navigation strategies rather than memorizing specific maze layouts, the environment uses three strictly separated sets of maze-generation seeds: **training**, **validation**, and **test**.

## 5.1 Disjoint Seed Ranges

Each split is defined by a dedicated, non-overlapping range of integer seeds:

| Split | Seed Range | Number of Mazes | Purpose |
|---|---|---:|---|
| **Train** | `0` – `9,999` | 10,000 | Training the agents during `train.py` |
| **Validation** | `10,000` – `10,049` | 50 | Hyperparameter tuning (`base.yaml`) and best-model checkpointing during training |
| **Test** | `20,000` – `20,099` | 100 | Final, unbiased evaluation in `evaluate.py` |

Leaving wide gaps between the seed ranges ensures that even if a split is expanded later, there is no risk of overlap.

## 5.2 Training Maze Sampling

During training (`train.py`), each new episode samples a random seed uniformly from the training range (`0` – `9,999`).

Because the pool contains 10,000 distinct mazes, the agent rarely encounters the exact same layout twice in a short span. This forces the agent to learn generalizable exploration and memory-based navigation behaviors instead of memorizing fixed paths.

## 5.3 Validation Usage

The validation set (`10,000` – `10,049`) serves two roles:

- **Hyperparameter tuning:** Shared training parameters in `configs/base.yaml` (such as learning rate, batch size, and total timesteps) are tuned using validation performance without ever inspecting test results.
- **Checkpointing:** During `train.py`, the agent is periodically evaluated on the 50 validation mazes to monitor generalization progress and optionally save the best-performing model checkpoint.

## 5.4 Test Evaluation Protocol

Final performance is measured by `evaluate.py` on the 100 unseen test mazes (`20,000` – `20,099`):

- **Deterministic policy:** Each trained model is evaluated using deterministic action selection (`deterministic=True`) for **1 episode per test maze** (100 episodes total per trained model).
- **Identical benchmark:** All **27 trained models** (3 agents × 3 field-of-view sizes × 3 seeds) are tested on the exact same 100 test mazes so that every row in `results/summary.csv` is directly comparable.
- **Strict isolation:** Test mazes are never used during training, tuning, or model selection.

## 5.5 Overlap Prevention and Verification

To guarantee data integrity across the pipeline, `tests/test_maze.py` includes automated checks verifying that:

1. The training, validation, and test seed sets are completely disjoint (zero intersection).
2. Generating a maze with the same seed always reproduces the exact same grid layout, start position, and goal position.
3. Every maze in the validation and test sets is solvable and has a valid shortest path.

# 6. The Three Agents

To isolate the effect of memory on navigation under partial observability, all three agents use **Proximal Policy Optimization (PPO)** and interact with the exact same 15 × 15 maze environment, reward function, and field-of-view condition (3 × 3, 5 × 5, or 7 × 7).

All agents are constructed through a single factory function `build_agent(name, env)` in `src/agents.py` using `stable-baselines3` (`PPO`) and `sb3-contrib` (`RecurrentPPO`).

## 6.1 Agent Comparison Overview

| Agent | Algorithm | Policy Class | Observation Wrapper | Flattened Input Dim (3×3 / 5×5 / 7×7) | Memory Mechanism |
|---|---|---|---|---|---|
| **Basic Agent** | `PPO` | `MlpPolicy` | None | 9 / 25 / 49 | None (current observation only) |
| **Stack Agent** | `PPO` | `MlpPolicy` | `VecFrameStack(n_stack=4)` | 36 / 100 / 196 | Fixed short-term window (last 4 frames) |
| **LSTM Agent** | `RecurrentPPO` | `MlpLstmPolicy` | None | 9 / 25 / 49 | Learned recurrent hidden state (LSTM) |

## 6.2 Basic Agent (PPO)

The Basic Agent serves as the memoryless baseline.

- **Implementation:** Standard `PPO` with `MlpPolicy` from `stable-baselines3`.
- **Input:** Flattens the current `V × V` observation grid into a 1D vector of length 9 (3 × 3), 25 (5 × 5), or 49 (7 × 7).
- **Memory:** None. Decisions depend strictly on the current step's local view.
- **Purpose:** Establishes the baseline performance achievable without any temporal memory, allowing us to measure the exact gain provided by frame stacking and recurrent memory at each visibility level.

## 6.3 Stack Agent (PPO + Frame Stacking)

The Stack Agent adds short-term visual history without changing the underlying feedforward PPO algorithm.

- **Implementation:** Standard `PPO` with `MlpPolicy`, wrapped with `VecFrameStack(n_stack=4)`.
- **Input:** Concatenates the 4 most recent `V × V` observations into a `4 × V × V` tensor, which `MlpPolicy` flattens into a 1D vector of length 36 (3 × 3), 100 (5 × 5), or 196 (7 × 7). At the start of an episode, earlier slots in the stack are zero-padded until 4 observations are collected.
- **Memory:** Fixed sliding window of 4 steps. Information older than 4 steps is discarded.
- **Purpose:** Tests whether short-term trajectory context (e.g., knowing which direction the agent just came from to avoid immediate backtracking) is sufficient to improve maze navigation.

## 6.4 LSTM Agent (Recurrent PPO)

The LSTM Agent uses a recurrent neural network to maintain an internal memory state across the entire episode.

- **Implementation:** `RecurrentPPO` with `MlpLstmPolicy` from `sb3-contrib`.
- **Input:** Flattens the current `V × V` observation into a vector of length 9 (3 × 3), 25 (5 × 5), or 49 (7 × 7) and passes it alongside the previous LSTM hidden and cell states.
- **Memory:** Learned internal state that persists across steps within an episode and resets automatically at each episode boundary.
- **Purpose:** Tests whether learned long-term memory enables more systematic exploration, fewer cell revisits, and higher success rates than both the memoryless baseline and fixed 4-frame stacking.

> **Evaluation note:** During `evaluate.py`, the rollout loop must explicitly track `lstm_states` and `episode_starts` and pass them to `model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)` so the LSTM maintains memory within each maze and resets cleanly between test mazes.

## 6.5 Shared Hyperparameters and Fair Comparison

To ensure that performance differences are caused by the memory mechanism and field of view rather than tuning advantages, all three agents load identical base PPO hyperparameters from `configs/base.yaml`:

- **Shared settings:** Learning rate (`3e-4`), rollout length (`n_steps`), batch size (`64`), update epochs (`10`), discount factor (`gamma = 0.99`), GAE lambda (`gae_lambda = 0.95`), clip range (`0.2`), and entropy coefficient (`0.01`).
- **Network architecture:** Standard MLP layers (`[64, 64]`) shared across agents, with `RecurrentPPO` adding only the LSTM layer (`lstm_hidden_size: 64`, `n_lstm_layers: 1`).
- **Reproducibility:** Each agent is trained across all 3 field-of-view sizes and 3 random seeds (9 runs per agent, 27 runs total), saving each trained checkpoint as a `.zip` file in `runs/models/`.

# 7. Experiment Grid (27 Runs)

To evaluate how memory mechanisms interact with visibility levels and training stability, the experiment executes a full factorial grid of **27 training runs**: **3 agents × 3 field-of-view sizes × 3 random seeds** (9 models for 3 × 3, 9 models for 5 × 5, and 9 models for 7 × 7).

## 7.1 Experimental Factors

| Factor | Values | Role |
|---|---|---|
| **Agent Architecture** | `basic`, `stack`, `lstm` | Independent variable (memory mechanism) |
| **Field of View** | `3 × 3`, `5 × 5`, `7 × 7` | Independent variable (partial observability level) |
| **Random Seed** | `0`, `1`, `2` | Repeated trials to measure variance and stability |
| **Maze Size** | `15 × 15` (fixed) | Controlled constant |
| **Max Episode Length** | `300` steps (fixed) | Controlled constant |
| **Training Budget** | `500,000` timesteps per run (configurable in `configs/base.yaml`) | Controlled constant |

## 7.2 Complete Run Matrix (27 Model Files)

Each run trains one model from scratch and saves its checkpoint using the naming convention `<agent>_v<view>_seed<seed>.zip` inside `runs/models/`.

### Group A — 3 × 3 Field of View (9 Runs)

| Run ID | Agent | View | Seed | Saved Model File |
|---|---|---|---:|---|
| `basic_v3_seed0` | Basic Agent (`PPO`) | 3 × 3 | 0 | `runs/models/basic_v3_seed0.zip` |
| `basic_v3_seed1` | Basic Agent (`PPO`) | 3 × 3 | 1 | `runs/models/basic_v3_seed1.zip` |
| `basic_v3_seed2` | Basic Agent (`PPO`) | 3 × 3 | 2 | `runs/models/basic_v3_seed2.zip` |
| `stack_v3_seed0` | Stack Agent (`PPO` + 4-Frame Stack) | 3 × 3 | 0 | `runs/models/stack_v3_seed0.zip` |
| `stack_v3_seed1` | Stack Agent (`PPO` + 4-Frame Stack) | 3 × 3 | 1 | `runs/models/stack_v3_seed1.zip` |
| `stack_v3_seed2` | Stack Agent (`PPO` + 4-Frame Stack) | 3 × 3 | 2 | `runs/models/stack_v3_seed2.zip` |
| `lstm_v3_seed0` | LSTM Agent (`RecurrentPPO`) | 3 × 3 | 0 | `runs/models/lstm_v3_seed0.zip` |
| `lstm_v3_seed1` | LSTM Agent (`RecurrentPPO`) | 3 × 3 | 1 | `runs/models/lstm_v3_seed1.zip` |
| `lstm_v3_seed2` | LSTM Agent (`RecurrentPPO`) | 3 × 3 | 2 | `runs/models/lstm_v3_seed2.zip` |

### Group B — 5 × 5 Field of View (9 Runs)

| Run ID | Agent | View | Seed | Saved Model File |
|---|---|---|---:|---|
| `basic_v5_seed0` | Basic Agent (`PPO`) | 5 × 5 | 0 | `runs/models/basic_v5_seed0.zip` |
| `basic_v5_seed1` | Basic Agent (`PPO`) | 5 × 5 | 1 | `runs/models/basic_v5_seed1.zip` |
| `basic_v5_seed2` | Basic Agent (`PPO`) | 5 × 5 | 2 | `runs/models/basic_v5_seed2.zip` |
| `stack_v5_seed0` | Stack Agent (`PPO` + 4-Frame Stack) | 5 × 5 | 0 | `runs/models/stack_v5_seed0.zip` |
| `stack_v5_seed1` | Stack Agent (`PPO` + 4-Frame Stack) | 5 × 5 | 1 | `runs/models/stack_v5_seed1.zip` |
| `stack_v5_seed2` | Stack Agent (`PPO` + 4-Frame Stack) | 5 × 5 | 2 | `runs/models/stack_v5_seed2.zip` |
| `lstm_v5_seed0` | LSTM Agent (`RecurrentPPO`) | 5 × 5 | 0 | `runs/models/lstm_v5_seed0.zip` |
| `lstm_v5_seed1` | LSTM Agent (`RecurrentPPO`) | 5 × 5 | 1 | `runs/models/lstm_v5_seed1.zip` |
| `lstm_v5_seed2` | LSTM Agent (`RecurrentPPO`) | 5 × 5 | 2 | `runs/models/lstm_v5_seed2.zip` |

### Group C — 7 × 7 Field of View (9 Runs)

| Run ID | Agent | View | Seed | Saved Model File |
|---|---|---|---:|---|
| `basic_v7_seed0` | Basic Agent (`PPO`) | 7 × 7 | 0 | `runs/models/basic_v7_seed0.zip` |
| `basic_v7_seed1` | Basic Agent (`PPO`) | 7 × 7 | 1 | `runs/models/basic_v7_seed1.zip` |
| `basic_v7_seed2` | Basic Agent (`PPO`) | 7 × 7 | 2 | `runs/models/basic_v7_seed2.zip` |
| `stack_v7_seed0` | Stack Agent (`PPO` + 4-Frame Stack) | 7 × 7 | 0 | `runs/models/stack_v7_seed0.zip` |
| `stack_v7_seed1` | Stack Agent (`PPO` + 4-Frame Stack) | 7 × 7 | 1 | `runs/models/stack_v7_seed1.zip` |
| `stack_v7_seed2` | Stack Agent (`PPO` + 4-Frame Stack) | 7 × 7 | 2 | `runs/models/stack_v7_seed2.zip` |
| `lstm_v7_seed0` | LSTM Agent (`RecurrentPPO`) | 7 × 7 | 0 | `runs/models/lstm_v7_seed0.zip` |
| `lstm_v7_seed1` | LSTM Agent (`RecurrentPPO`) | 7 × 7 | 1 | `runs/models/lstm_v7_seed1.zip` |
| `lstm_v7_seed2` | LSTM Agent (`RecurrentPPO`) | 7 × 7 | 2 | `runs/models/lstm_v7_seed2.zip` |

## 7.3 Training Execution Protocol

All 27 runs are launched through `train.py` using identical base hyperparameters from `configs/base.yaml`:

- **Controlled seeding:** Before each run starts, the training seed (`0`, `1`, or `2`) initializes Python `random`, NumPy, PyTorch, the training environment sampler, and the PPO policy weights.
- **Training maze sampling:** Every episode draws a maze uniformly at random from the training split (`0` – `9,999`).
- **Validation monitoring:** At regular timestep intervals during training, each model is evaluated on the 50 validation mazes (`10,000` – `10,049`) using its assigned field of view to record learning curves and save the best-performing checkpoint.
- **Logging:** Per-run training curves and validation logs are stored under `runs/logs/<run_id>/`.

## 7.4 Evaluation and Aggregation Protocol

Once all 27 models finish training, `evaluate.py` runs the final benchmark:

- **Total test episodes:** Each of the 27 checkpoints is evaluated for 1 deterministic episode (`deterministic=True`) on each of the 100 unseen test mazes (`20,000` – `20,099`), producing **2,700 test episodes in total** (900 per view size).
- **Per-run summary:** Each of the 27 models produces one summary row in `results/summary.csv` recording its average test metrics across the 100 mazes.
- **Cross-seed aggregation:** For final tables and plots, results are grouped by `(agent, view_size)` into 9 agent-view pairs and reported as **mean ± standard deviation** across the 3 seeds (`0`, `1`, `2`), allowing direct comparison across both memory mechanisms and visibility levels.

# 8. Step-by-Step Pipeline

This section defines the repository structure and the sequential local workflow used to build, verify, train, evaluate, and analyze all **27 experiments** (3 agents × 3 views × 3 seeds) through YAML-configured Python scripts.

## 8.1 Project Directory Structure

```text
forgetful-explorer/
│
├── README.md                  # Goal, setup, how to run, results, license
├── requirements.txt           # Packages with versions
├── .gitignore                 # Ignore runs/ and cache files
│
├── configs/                   # Experiment settings (YAML)
│   │                          # Read by train.py and evaluate.py
│   │                          # Run with --config
│   │
│   ├── base.yaml              # Shared settings: learning rate, steps, maze size
│   ├── exp_basic_v3_s1.yaml   # Basic agent, view 3, seed 1
│   ├── exp_basic_v3_s2.yaml
│   ├── exp_basic_v3_s3.yaml
│   ├── exp_basic_v5_s1.yaml
│   ├── ...                    # Same pattern for views 5 and 7
│   │
│   ├── exp_stack_v3_s1.yaml   # Stack agent, view 3, seed 1
│   ├── ...                    # Same pattern as basic
│   │
│   ├── exp_lstm_v3_s1.yaml    # LSTM agent, view 3, seed 1
│   └── ...                    # Same pattern as basic
│                              # Total: 3 agents x 3 views x 3 seeds = 27 files
│
├── src/
│   │
│   ├── env/
│   │   ├── maze.py            # Generates mazes from seeds
│   │   │                      # Checks solvability and shortest path
│   │   │                      # Knows nothing about agents
│   │   │
│   │   └── maze_env.py        # Game environment: rules, rewards, partial view
│   │                          # reset() starts an episode
│   │                          # step(action) moves the agent
│   │                          # Returns observation, reward, done
│   │
│   ├── agents.py              # build_agent(name, env)
│   │                          # basic = PPO
│   │                          # stack = PPO + frame stacking
│   │                          # lstm = RecurrentPPO
│   │
│   ├── train.py               # Trains ONE agent from ONE config
│   │                          # Saves model in runs/models/
│   │                          # Appends training metrics to training_logs.csv
│   │
│   ├── evaluate.py            # Tests ONE trained agent on unseen mazes
│   │                          # Writes ONE row to results/summary.csv
│   │                          # Replaces existing row if same experiment exists
│   │
│   └── analyze.py             # Reads summary.csv and training_logs.csv
│                              # Generates plots and statistics
│
├── scripts/
│   ├── smoke_test.sh          # Quick 1-minute test: train + evaluate
│   │
│   └── run_grid.sh            # Runs all 27 experiments sequentially
│                              # Calls train.py once per exp_*.yaml
│                              # Prevents simultaneous CSV writes
│
├── tests/
│   ├── test_maze.py           # Solvable mazes, reproducibility,
│   │                          # no train/test overlap
│   │
│   └── test_env.py            # Observation shapes, wall collisions,
│                              # partial-view restrictions
│
├── docs/
│   ├── design.md              # FULL PROJECT DOCUMENT (10 parts)
│   │                          # 1. Goal and research question
│   │                          # 2. Environment
│   │                          # 3. Observation
│   │                          # 4. Reward
│   │                          # 5. Train/test split
│   │                          # 6. Three agents
│   │                          # 7. Experiment grid (27 runs)
│   │                          # 8. Step-by-step pipeline
│   │                          # 9. Metrics and expected results
│   │
│   └── report/                # Final report and presentation slides
│
├── results/
│   └── summary.csv            # ONE row per experiment (27 rows)
│                              # agent, view, seed, success_rate,
│                              # steps_to_goal, path_efficiency
│
├── figures/                   # Generated automatically by analyze.py
│   ├── agent_comparison.png   # Basic vs Stack vs LSTM
│   ├── view_size_effect.png   # Effect of view size
│   └── heatmap_lstm.png       # LSTM agent's movement heatmap
│
└── runs/                      # Training artifacts (not pushed to GitHub)
    │
    ├── models/                # 27 trained models
    │   ├── basic_v3_s1.zip
    │   ├── basic_v3_s2.zip
    │   ├── basic_v3_s3.zip
    │   ├── basic_v5_s1.zip
    │   ├── ...
    │   ├── stack_v3_s1.zip
    │   ├── ...
    │   ├── lstm_v3_s1.zip
    │   └── ...                # Total: 27 model files
    │
    └── training_logs.csv      # ONE shared CSV for all experiments
                               # agent, view, seed, timestep,
                               # episode_reward, policy_loss, value_loss
```

## 8.2 Pipeline Stages

Each stage builds on the previous one. All experiment runs are driven by YAML configs (`--config`) so every model and result row can be reproduced cleanly on a local machine.

### Stage 1 — Local Setup and YAML Configuration

1. Set up a local Python virtual environment and install pinned packages from `requirements.txt`.
2. Configure `.gitignore` to exclude `runs/` and local cache files from Git tracking while keeping `configs/`, `results/summary.csv`, and `figures/` version-controlled.
3. Define shared hyperparameters, maze dimensions (`15 × 15`), step limit (`300`), reward rules, and disjoint seed splits inside `configs/base.yaml`.
4. Create the 27 experiment files (`configs/exp_<agent>_v<view>_s<seed>.yaml`) overriding only `agent` (`basic`, `stack`, `lstm`), `view` (`3`, `5`, `7`), and `seed` (`1`, `2`, `3`).

### Stage 2 — Maze Generator (`src/env/maze.py`)

1. Implement seed-based Recursive Backtracking maze generation completely decoupled from agent or RL logic.
2. Add solvability verification and shortest-path computation for evaluation reference.
3. Verify with `tests/test_maze.py` that identical seeds reproduce identical layouts, all generated mazes are solvable, and train, validation, and test seed sets have zero overlap.

### Stage 3 — Partially Observable Environment (`src/env/maze_env.py`)

1. Implement the Gymnasium environment exposing `reset()` and `step(action)` with configurable partial visibility (`3 × 3`, `5 × 5`, or `7 × 7`).
2. Enforce movement rules, boundary wall padding inside the active view window, the Section 4 reward function, and 300-step episode termination.
3. Verify with `tests/test_env.py` that observation shapes match the configured view size, wall collisions behave correctly, and no information outside the local window leaks to the agent.

### Stage 4 — Agent Factory (`src/agents.py`)

1. Implement `build_agent(name, env)` to instantiate all three architectures from shared `configs/base.yaml` parameters:
   - `basic`: `PPO` (`MlpPolicy`)
   - `stack`: `PPO` (`MlpPolicy`) wrapped with 4-frame stacking
   - `lstm`: `RecurrentPPO` (`MlpLstmPolicy`)

### Stage 5 — Automated Unit Tests and Smoke Test

1. Run `pytest tests/` to validate `tests/test_maze.py` and `tests/test_env.py`.
2. Run `scripts/smoke_test.sh` for a quick 1-minute end-to-end check (short `src/train.py` run followed by `src/evaluate.py`) to confirm config loading, checkpoint saving, and CSV writing before launching the full grid.

### Stage 6 — Sequential 27-Run Training Grid (`src/train.py` and `scripts/run_grid.sh`)

1. `src/train.py --config configs/exp_<agent>_v<view>_s<seed>.yaml` trains a single agent on mazes sampled from the training split, saves the final checkpoint to `runs/models/<agent>_v<view>_s<seed>.zip`, and appends training progress (`agent, view, seed, timestep, episode_reward, policy_loss, value_loss`) to the shared `runs/training_logs.csv`.
2. `scripts/run_grid.sh` loops through all 27 `configs/exp_*.yaml` files **sequentially** on the local machine. Running one experiment at a time prevents simultaneous writes from corrupting `runs/training_logs.csv`.

### Stage 7 — Deterministic Evaluation (`src/evaluate.py`)

1. Run `src/evaluate.py --config configs/exp_<agent>_v<view>_s<seed>.yaml` for each of the 27 trained checkpoints on the unseen test mazes (`deterministic=True`), properly resetting LSTM hidden states between episodes for `lstm` models.
2. Each run writes **one summary row** (`agent, view, seed, success_rate, steps_to_goal, path_efficiency`) to `results/summary.csv`.
3. If an experiment row with the same `(agent, view, seed)` already exists in `results/summary.csv`, `evaluate.py` replaces it in place so re-evaluating a model never creates duplicate rows.

### Stage 8 — Aggregation and Figure Generation (`src/analyze.py`)

1. Run `src/analyze.py` to read `results/summary.csv` and `runs/training_logs.csv`.
2. Compute cross-seed statistics across seeds `1`, `2`, and `3` for each `(agent, view)` pair.
3. Automatically export comparison figures to `figures/` (`agent_comparison.png`, `view_size_effect.png`, and `heatmap_lstm.png`) for analysis in Section 9 and inclusion in `docs/report/`.

## 8.3 Verification Checks

Each phase must pass its local verification check before moving forward:

| Phase | Command or Artifact | Pass Condition |
|---|---|---|
| **Core Environment (Stages 2–3)** | `pytest tests/` | All checks in `test_maze.py` and `test_env.py` pass with 0 failures |
| **End-to-End Dry Run (Stage 5)** | `bash scripts/smoke_test.sh` | Completes in ~1 minute, saves a test `.zip` model, and writes clean CSV rows |
| **Full Training Grid (Stage 6)** | `runs/models/` and `runs/training_logs.csv` | Exactly 27 `.zip` checkpoints (`s1`, `s2`, `s3` across all 3 agents and 3 views) and valid appended log rows |
| **Benchmark Evaluation (Stage 7)** | `results/summary.csv` | Exactly 27 unique rows (one per experiment) with no duplicate `(agent, view, seed)` keys or missing values |
| **Final Analysis (Stage 8)** | `figures/` | `agent_comparison.png`, `view_size_effect.png`, and `heatmap_lstm.png` generated without errors |

# 9. Metrics and Expected Results

This section defines the exact evaluation metrics written to `results/summary.csv`, the training diagnostics logged in `runs/training_logs.csv`, the figures generated by `src/analyze.py`, and the pre-experiment hypotheses tested across all 27 runs.

## 9.1 Evaluation Metrics (`results/summary.csv`)

Running `src/evaluate.py` on a trained model evaluates it deterministically (`deterministic=True`) on the unseen test mazes and writes **one row per experiment** (27 rows total) with the following columns:

| Column | Type | Definition | Interpretation |
|---|---|---|---|
| `agent` | string | Agent architecture (`basic`, `stack`, or `lstm`) | Experimental factor 1 |
| `view` | int | Partial observation window size (`3`, `5`, or `7`) | Experimental factor 2 |
| `seed` | int | Random seed (`1`, `2`, or `3`) | Replication index |
| `success_rate` | float (`0.0`–`1.0`) | `solved_episodes / total_test_episodes` within the 300-step cap | Primary performance metric; higher is better |
| `steps_to_goal` | float | Mean steps taken to reach the goal across **solved** test episodes (`NaN` if 0 episodes succeed) | Measures navigation speed without distortion from 300-step timeouts; lower is better |
| `path_efficiency` | float (`0.0`–`1.0`) | Mean of `shortest_path_length / steps_taken` across **solved** test episodes (`NaN` if 0 episodes succeed) | Compares agent trajectory against the optimal BFS shortest path from `src/env/maze.py`; `1.0` is optimal, lower values indicate wandering or backtracking |

**Reporting convention:** Because `steps_to_goal` and `path_efficiency` are conditioned on solved episodes, they must always be interpreted alongside `success_rate`. An agent that solves only 5% of easy mazes quickly does not outperform an agent that solves 85% of mazes with moderate backtracking.

## 9.2 Training Diagnostics (`runs/training_logs.csv`)

During training, `src/train.py` appends periodic records for all 27 runs into one shared CSV (`runs/training_logs.csv`) to verify learning stability and sample efficiency:

| Column | Type | Purpose | Healthy Training Signal |
|---|---|---|---|
| `agent`, `view`, `seed` | string / int | Identifies which of the 27 runs produced the row | Matches the corresponding `configs/exp_*.yaml` file |
| `timestep` | int | Cumulative environment steps completed | Increases monotonically up to the training budget in `configs/base.yaml` |
| `episode_reward` | float | Rolling mean episodic return during training | Trends upward and stabilizes; reveals whether `lstm` learns slower initially before overtaking `basic` and `stack` |
| `policy_loss` | float | PPO clipped surrogate objective loss | Remains small and bounded without persistent divergence |
| `value_loss` | float | Critic value-function MSE loss | Decreases as return predictions improve; spikes indicate reward instability or poor hyperparameter scaling |

## 9.3 Statistical Aggregation and Generated Figures (`src/analyze.py`)

`src/analyze.py` loads `results/summary.csv` and `runs/training_logs.csv`, groups the 27 experiment rows into **9 `(agent, view)` configurations**, and computes the **mean and standard deviation across seeds `1`, `2`, and `3`** for `success_rate`, `steps_to_goal`, and `path_efficiency`.

It automatically exports three figures into `figures/`:

| Output File | Data Source | Visualization | Question Answered |
|---|---|---|---|
| `figures/agent_comparison.png` | `results/summary.csv` | Grouped bar chart (mean ± std across seeds) comparing `basic`, `stack`, and `lstm` across metrics | Which memory mechanism generalizes best to unseen mazes? |
| `figures/view_size_effect.png` | `results/summary.csv` | Line plot with error bars showing `success_rate` and `path_efficiency` across `view = 3, 5, 7` for each agent | How strongly does expanding partial visibility improve navigation, and where does memory matter most? |
| `figures/heatmap_lstm.png` | Evaluated `lstm` rollouts on a representative unseen test maze | 2D grid visitation-frequency heatmap overlaid on the `15 × 15` maze layout | Does the `lstm` agent explore systematically and backtrack cleanly out of dead ends, or get trapped in loops? |

## 9.4 Expected Results (Pre-Experiment Hypotheses)

All expectations below are **hypotheses to be tested**, not observed outcomes. They follow directly from the partial-observability constraints of `15 × 15` mazes:

1. **H1 — Memory Hierarchy (`lstm > stack > basic`):**
   - `basic` relies solely on the current local frame and suffers from **perceptual aliasing** (different corridors and junctions produce identical observations), causing oscillation and frequent 300-step timeouts.
   - `stack` (4-frame history) encodes recent motion direction, helping it avoid immediate back-and-forth loops and short dead ends, but it forgets visited branches once they fall outside the 4-step window.
   - `lstm` retains an internal hidden state across the entire episode, enabling systematic backtracking from long dead ends and yielding the highest `success_rate` and `path_efficiency`.

2. **H2 — View-Size Gain (`7 × 7 > 5 × 5 > 3 × 3`):**
   - Increasing `view` from `3` to `5` to `7` reveals surrounding walls and junctions earlier, reducing perceptual aliasing and raising `success_rate` while lowering `steps_to_goal` across all three agents.

3. **H3 — Memory × Observability Interaction:**
   - The performance advantage of `lstm` over `basic` and `stack` will be **largest at `view = 3`** (severe partial observability, where reactive policies fail most often) and **narrower at `view = 7`** (where local spatial context resolves many corridor ambiguities without long-term memory).

4. **H4 — Qualitative Behavior in `figures/heatmap_lstm.png`:**
   - On unseen test mazes, a well-trained `lstm` agent is expected to show low cell-revisit counts along the main solution corridor and at most 2 visits per cell inside dead ends (one entry pass, one exit pass), contrasting with high-density oscillation hotspots typical of memoryless agents.

### Expected Relative Performance Matrix

| View Size | Agent | Expected `success_rate` | Expected `steps_to_goal` | Expected `path_efficiency` | Expected Dominant Behavior |
|---|---|---|---|---|---|
| `3 × 3` | `basic` | Low | High (near step cap) | Low | Severe aliasing; frequent back-and-forth loops |
| `3 × 3` | `stack` | Low–Moderate | Moderate–High | Low–Moderate | Escapes 1–2 cell loops; stalls in deeper dead ends |
| `3 × 3` | `lstm` | Moderate–High | Moderate | Moderate–High | Systematic exploration and dead-end backtracking |
| `5 × 5` | `basic` | Low–Moderate | High | Low–Moderate | Navigates open turns; still loops at symmetric junctions |
| `5 × 5` | `stack` | Moderate | Moderate | Moderate | Smooth local wall-following; occasional revisits |
| `5 × 5` | `lstm` | High | Low–Moderate | High | Consistent solving with minimal redundant traversal |
| `7 × 7` | `basic` | Moderate | Moderate | Moderate | Local context prevents most short-range loops |
| `7 × 7` | `stack` | Moderate–High | Low–Moderate | Moderate–High | Strong local lookahead; approaches `lstm` on simpler mazes |
| `7 × 7` | `lstm` | Highest | Lowest | Highest | Near-optimal corridor selection and fast recovery from dead ends |

## 9.5 Diagnostic Sanity Checks for Unexpected Results

If empirical results deviate sharply from the hypotheses above, use the table below to diagnose implementation issues before interpreting findings:

| Unexpected Observation | Likely Cause to Check |
|---|---|
| `basic` matches `lstm` at `view = 3` | Coordinate or goal-position leakage in `src/env/maze_env.py`, or train/test seed overlap in `src/env/maze.py` |
| `lstm` underperforms `stack` across all views | Missing hidden-state resets between episodes in `src/evaluate.py`, insufficient training timesteps, or rollout length (`n_steps`) too short for `RecurrentPPO` |
| High variance across seeds `1, 2, 3` | Learning rate too high, reward scale imbalance, or too few test mazes in `src/evaluate.py` |
| `path_efficiency > 1.0` | Bug in shortest-path calculation (`src/env/maze.py`) or step counting (`src/env/maze_env.py`) |