"""Simulation engine and data loaders for The Forgetful Explorer Streamlit UI."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st
import torch as th
import yaml
from stable_baselines3.common.utils import set_random_seed

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import AGENT_NAMES, is_recurrent, load_agent  # noqa: E402
from src.env.maze import DIRS, FLOOR, WALL, Cell, Maze, maze_from_config, split_seeds  # noqa: E402
from src.env.maze_env import MazeEnv  # noqa: E402

ACTION_LABELS = ("Up", "Down", "Left", "Right")
AGENT_DISPLAY = {
    "basic": "Basic (Memoryless PPO)",
    "stack": "Stack (4-Frame PPO)",
    "lstm": "LSTM (Recurrent PPO)",
}


@dataclass
class RolloutResult:
    """Complete step-by-step trace of one agent on one maze."""

    agent: str
    view_size: int
    seed: int
    maze: Maze
    positions: list[Cell]           # length T + 1 (includes start at t=0)
    actions: list[int]              # length T
    action_probs: list[np.ndarray]  # length T, each shape (4,)
    local_views: list[np.ndarray]   # length T + 1, each shape (V, V) uint8
    visit_grids: list[np.ndarray]   # length T + 1, cumulative counts (N, N) uint16
    revisit_flags: list[bool]       # length T (True if move landed on visited cell)
    wall_hit_flags: list[bool]      # length T (True if move bumped into a wall)
    solved: bool
    steps: int
    revisit_rate: float
    unique_cells: int
    wall_hits: int
    path_efficiency: float
    wiped_at: Optional[int] = None


def resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


@st.cache_data
def load_base_config(config_path: str = "configs/base.yaml") -> dict[str, Any]:
    path = resolve_path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Base config not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_test_seeds(cfg: dict[str, Any]) -> list[int]:
    return list(split_seeds(cfg, "test"))


def get_checkpoint_path(
    cfg: dict[str, Any],
    agent: str,
    view_size: int,
    seed: int,
    which: str = "best",
) -> Path:
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    suffix = "" if which == "best" else "_final"
    return models_dir / f"{agent}_v{view_size}_seed{seed}{suffix}.zip"


def extract_local_view(
    maze: Maze,
    pos: Cell,
    view_size: int,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Extract the exact V x V integer-encoded observation centered on `pos`."""
    enc = cfg.get("observation", {}).get("encoding", {})
    obs_empty = int(enc.get("empty", 1))
    obs_wall = int(enc.get("wall", 2))
    obs_goal = int(enc.get("goal", 3))
    obs_agent = int(enc.get("agent", 4))

    rad = view_size // 2
    encoded = np.where(maze.grid == WALL, obs_wall, obs_empty).astype(np.uint8)
    padded = np.pad(encoded, pad_width=rad, mode="constant", constant_values=obs_wall)

    r, c = pos
    obs = padded[r : r + 2 * rad + 1, c : c + 2 * rad + 1].copy()
    gr, gc = maze.goal
    if abs(gr - r) <= rad and abs(gc - c) <= rad:
        obs[gr - r + rad, gc - c + rad] = obs_goal
    obs[rad, rad] = obs_agent
    return obs


def _unwrap_maze_env(vec_env: Any) -> MazeEnv:
    cur = vec_env
    while hasattr(cur, "venv"):
        cur = cur.venv
    return cur.envs[0].unwrapped


def _get_action_probs(
    model: Any,
    obs: np.ndarray,
    recurrent: bool,
    lstm_states: Any,
    episode_starts: np.ndarray,
) -> np.ndarray:
    """Extract action probabilities [Up, Down, Left, Right] without mutating state."""
    try:
        obs_tensor, _ = model.policy.obs_to_tensor(obs)
        with th.no_grad():
            if recurrent:
                device = model.policy.device
                if lstm_states is None:
                    n_layers = model.policy.lstm_actor.num_layers
                    h_size = model.policy.lstm_actor.hidden_size
                    n_envs = obs.shape[0]
                    states_t = (
                        th.zeros((n_layers, n_envs, h_size), device=device),
                        th.zeros((n_layers, n_envs, h_size), device=device),
                    )
                else:
                    states_t = (
                        th.as_tensor(lstm_states[0], dtype=th.float32, device=device),
                        th.as_tensor(lstm_states[1], dtype=th.float32, device=device),
                    )
                ep_t = th.as_tensor(episode_starts, dtype=th.float32, device=device)
                dist, _ = model.policy.get_distribution(obs_tensor, states_t, ep_t)
            else:
                dist = model.policy.get_distribution(obs_tensor)
            probs = dist.distribution.probs.detach().cpu().numpy()[0]
            return probs.astype(np.float32)
    except Exception:
        return np.full(4, 0.25, dtype=np.float32)


@st.cache_resource(show_spinner=False)
def _load_cached_model(
    agent: str,
    view_size: int,
    seed: int,
    checkpoint_str: str,
    config_path: str = "configs/base.yaml",
) -> Any:
    cfg = load_base_config(config_path)
    raw_env = MazeEnv(cfg, split="test", view_size=view_size)
    return load_agent(agent, checkpoint_str, raw_env, device="cpu")


def run_rollout(
    cfg: dict[str, Any],
    agent: str,
    view_size: int,
    seed: int,
    maze_seed: int,
    deterministic: bool = False,
    rollout_rng_seed: Optional[int] = None,
    which_checkpoint: str = "best",
    wipe_at: Optional[int] = None,
) -> RolloutResult:
    """Run one complete episode for a trained agent on a specific maze seed.

    If `wipe_at` (> 0) is provided for a recurrent agent (LSTM), its hidden and cell
    states are reset to zeros right before selecting the action at step `wipe_at`.
    """
    ckpt = get_checkpoint_path(cfg, agent, view_size, seed, which=which_checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    model = _load_cached_model(agent, view_size, seed, str(ckpt))
    vec_env = model.get_env()
    raw_env = _unwrap_maze_env(vec_env)

    # Force this exact maze seed cleanly across all SB3 / Gymnasium versions
    raw_env.seed_pool = [int(maze_seed)]
    raw_env._seq_idx = 0

    if rollout_rng_seed is not None:
        set_random_seed(int(rollout_rng_seed))

    maze = maze_from_config(int(maze_seed), cfg)
    n = maze.grid_size
    recurrent = is_recurrent(agent)
    effective_wipe = (
        int(wipe_at)
        if (recurrent and wipe_at is not None and int(wipe_at) > 0)
        else None
    )

    obs = vec_env.reset()
    lstm_states = None
    episode_starts = np.ones((vec_env.num_envs,), dtype=bool)

    pos: Cell = maze.start
    visited: set[Cell] = {pos}
    counts = np.zeros((n, n), dtype=np.uint16)
    counts[pos] = 1

    positions: list[Cell] = [pos]
    actions: list[int] = []
    action_probs: list[np.ndarray] = []
    local_views: list[np.ndarray] = [extract_local_view(maze, pos, view_size, cfg)]
    visit_grids: list[np.ndarray] = [counts.copy()]
    revisit_flags: list[bool] = []
    wall_hit_flags: list[bool] = []

    revisit_moves = 0
    wall_hits = 0
    solved = False
    actually_wiped_at: Optional[int] = None
    max_steps = int(cfg["maze"]["max_steps"])

    for step_idx in range(max_steps):
        if effective_wipe is not None and step_idx == effective_wipe:
            lstm_states = None
            episode_starts = np.ones((vec_env.num_envs,), dtype=bool)
            actually_wiped_at = step_idx

        probs = _get_action_probs(model, obs, recurrent, lstm_states, episode_starts)
        action_probs.append(probs)

        if recurrent:
            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=deterministic,
            )
        else:
            action, _ = model.predict(obs, deterministic=deterministic)

        act = int(action[0])
        actions.append(act)

        obs, _rewards, dones, infos = vec_env.step(action)
        episode_starts = np.asarray(dones, dtype=bool)

        # Track movement identically to MazeEnv.step / replay_episode
        dr, dc = DIRS[act]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < n and 0 <= nc < n and maze.grid[nr, nc] == FLOOR:
            pos = (nr, nc)
            is_rev = pos in visited
            if is_rev:
                revisit_moves += 1
            else:
                visited.add(pos)
            counts[pos] += 1
            revisit_flags.append(is_rev)
            wall_hit_flags.append(False)
        else:
            wall_hits += 1
            revisit_flags.append(False)
            wall_hit_flags.append(True)

        positions.append(pos)
        local_views.append(extract_local_view(maze, pos, view_size, cfg))
        visit_grids.append(counts.copy())

        if dones[0]:
            solved = bool(infos[0].get("is_success", pos == maze.goal))
            break

    steps = len(actions)
    revisit_rate = (revisit_moves / steps) if steps > 0 else 0.0
    path_eff = (maze.shortest_path_length / steps) if (solved and steps > 0) else 0.0

    return RolloutResult(
        agent=agent,
        view_size=view_size,
        seed=seed,
        maze=maze,
        positions=positions,
        actions=actions,
        action_probs=action_probs,
        local_views=local_views,
        visit_grids=visit_grids,
        revisit_flags=revisit_flags,
        wall_hit_flags=wall_hit_flags,
        solved=solved,
        steps=steps,
        revisit_rate=revisit_rate,
        unique_cells=len(visited),
        wall_hits=wall_hits,
        path_efficiency=path_eff,
        wiped_at=actually_wiped_at,
    )


def run_all_agents(
    cfg: dict[str, Any],
    view_size: int,
    seed: int,
    maze_seed: int,
    deterministic: bool = False,
    rollout_rng_seed: Optional[int] = None,
    which_checkpoint: str = "best",
    wipe_at: Optional[int] = None,
) -> dict[str, RolloutResult]:
    """Run Basic, Stack, and LSTM on the exact same maze."""
    results: dict[str, RolloutResult] = {}
    for agent in AGENT_NAMES:
        results[agent] = run_rollout(
            cfg=cfg,
            agent=agent,
            view_size=view_size,
            seed=seed,
            maze_seed=maze_seed,
            deterministic=deterministic,
            rollout_rng_seed=rollout_rng_seed,
            which_checkpoint=which_checkpoint,
            wipe_at=wipe_at if is_recurrent(agent) else None,
        )
    return results


@st.cache_data
def load_results_csvs(
    config_path: str = "configs/base.yaml",
) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load summary.csv and episodes.csv if present."""
    cfg = load_base_config(config_path)
    summary_path = resolve_path(cfg["paths"]["summary_csv"])
    episodes_path = resolve_path(cfg["paths"]["episodes_csv"])

    summary_df = pd.read_csv(summary_path) if summary_path.is_file() else None
    episodes_df = pd.read_csv(episodes_path) if episodes_path.is_file() else None
    return summary_df, episodes_df
 