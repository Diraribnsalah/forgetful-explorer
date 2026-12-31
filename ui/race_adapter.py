"""Adapter layer uniting RL rollouts, LSTM memory wipe, and Wall Follower baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.env.maze import FLOOR, Maze, maze_from_config
from ui.engine import RolloutResult, get_test_seeds, run_all_agents, run_rollout

_HEADINGS: list[tuple[int, int]] = [(-1, 0), (0, 1), (1, 0), (0, -1)]

AGENT_META: dict[str, dict[str, str]] = {
    "basic": {"label": "Basic", "color": "#f0a04b", "desc": "Current window only"},
    "stack": {"label": "Stack", "color": "#b39dff", "desc": "Last 4 windows"},
    "lstm": {"label": "LSTM", "color": "#4fd1c5", "desc": "Recurrent hidden state"},
    "wall": {"label": "Wall follower", "color": "#94a3b8", "desc": "Right-hand rule baseline"},
}


def run_wall_follower(maze: Maze, max_steps: int = 300) -> dict[str, Any]:
    """Deterministic right-hand rule wall follower on a simply-connected maze."""
    n = maze.grid_size
    pos = maze.start
    heading = 1

    path: list[list[int]] = [[int(pos[0]), int(pos[1])]]
    bumps: list[int] = [0]
    counts = np.zeros((n, n), dtype=int)
    counts[pos] = 1
    visited = {pos}
    revisits = 0
    solved = pos == maze.goal

    for _ in range(max_steps):
        if solved:
            break
        moved = False
        for offset in (1, 0, -1, 2):
            nh = (heading + offset) % 4
            dr, dc = _HEADINGS[nh]
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < n and 0 <= nc < n and maze.grid[nr, nc] == FLOOR:
                pos = (nr, nc)
                heading = nh
                moved = True
                break

        if moved:
            if pos in visited:
                revisits += 1
            else:
                visited.add(pos)
            counts[pos] += 1
            bumps.append(bumps[-1])
        else:
            bumps.append(bumps[-1] + 1)

        path.append([int(pos[0]), int(pos[1])])
        if pos == maze.goal:
            solved = True
            break

    steps = len(path) - 1
    revisit_rate = (revisits / steps) if steps > 0 else 0.0
    return {
        "path": path,
        "bumps": bumps,
        "counts": counts.tolist(),
        "solved": bool(solved),
        "steps": int(steps),
        "wall_hits": int(bumps[-1]),
        "revisit_rate": float(revisit_rate),
        "unique_cells": int(len(visited)),
        "action_probs": None,
        "wiped_at": None,
    }


def _normalize_rl_result(res: RolloutResult) -> dict[str, Any]:
    path = [[int(p[0]), int(p[1])] for p in res.positions]
    cum_bumps = [0] + [int(v) for v in np.cumsum(res.wall_hit_flags)]
    counts = res.visit_grids[-1].astype(int).tolist()
    probs_list = [[float(v) for v in row] for row in res.action_probs]

    return {
        "path": path,
        "bumps": cum_bumps,
        "counts": counts,
        "solved": bool(res.solved),
        "steps": int(res.steps),
        "wall_hits": int(res.wall_hits),
        "revisit_rate": float(res.revisit_rate),
        "unique_cells": int(res.unique_cells),
        "action_probs": probs_list,
        "wiped_at": res.wiped_at,
    }


@st.cache_data(show_spinner=False)
def run_race_bundle(
    cfg: dict[str, Any],
    view_size: int,
    model_seed: int,
    maze_seed: int,
    which_checkpoint: str = "best",
) -> dict[str, Any]:
    """Run Basic, Stack, LSTM, and Wall Follower on a single maze."""
    maze = maze_from_config(int(maze_seed), cfg)
    max_steps = int(cfg.get("maze", {}).get("max_steps", 300))

    raw_rl = run_all_agents(
        cfg=cfg,
        view_size=int(view_size),
        seed=int(model_seed),
        maze_seed=int(maze_seed),
        deterministic=False,
        rollout_rng_seed=2,
        which_checkpoint=which_checkpoint,
    )
    runs: dict[str, Any] = {
        k: _normalize_rl_result(raw_rl[k])
        for k in ("basic", "stack", "lstm")
        if k in raw_rl
    }
    runs["wall"] = run_wall_follower(maze, max_steps=max_steps)

    return {
        "maze_seed": int(maze_seed),
        "view": int(view_size),
        "model_seed": int(model_seed),
        "which_checkpoint": which_checkpoint,
        "max_steps": max_steps,
        "wipe_at": -1,
        "grid": (maze.grid != FLOOR).astype(int).tolist(),
        "start": [int(maze.start[0]), int(maze.start[1])],
        "goal": [int(maze.goal[0]), int(maze.goal[1])],
        "shortest_path": [[int(p[0]), int(p[1])] for p in (maze.shortest_path or [])],
        "shortest_path_length": int(maze.shortest_path_length),
        "runs": runs,
    }


@st.cache_data(show_spinner=False)
def run_wiped_lstm(
    cfg: dict[str, Any],
    view_size: int,
    model_seed: int,
    maze_seed: int,
    wipe_at: int,
    which_checkpoint: str = "best",
) -> dict[str, Any]:
    """Re-run only the LSTM agent with its hidden state wiped at step `wipe_at`."""
    res = run_rollout(
        cfg=cfg,
        agent="lstm",
        view_size=int(view_size),
        seed=int(model_seed),
        maze_seed=int(maze_seed),
        deterministic=False,
        rollout_rng_seed=2,
        which_checkpoint=which_checkpoint,
        wipe_at=int(wipe_at),
    )
    return _normalize_rl_result(res)


@st.cache_data(show_spinner=False)
def compute_wall_follower_benchmark(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Wall Follower across all test mazes for Results comparison."""
    test_seeds = get_test_seeds(cfg)
    max_steps = int(cfg.get("maze", {}).get("max_steps", 300))
    allowed_views = cfg.get("observation", {}).get("allowed_views", [3, 5, 7])

    ep_rows: list[dict[str, Any]] = []
    for m_seed in test_seeds:
        maze = maze_from_config(int(m_seed), cfg)
        wf = run_wall_follower(maze, max_steps=max_steps)
        eff = (maze.shortest_path_length / wf["steps"]) if (wf["solved"] and wf["steps"] > 0) else 0.0
        for v in allowed_views:
            ep_rows.append(
                {
                    "agent": "wall",
                    "view": int(v),
                    "seed": 0,
                    "maze_seed": int(m_seed),
                    "solved": bool(wf["solved"]),
                    "steps": int(wf["steps"]),
                    "shortest_path_length": int(maze.shortest_path_length),
                    "path_efficiency": float(eff),
                    "revisit_rate": float(wf["revisit_rate"]),
                    "unique_cells": int(wf["unique_cells"]),
                    "wall_hits": int(wf["wall_hits"]),
                }
            )

    ep_df = pd.DataFrame(ep_rows)
    sum_rows: list[dict[str, Any]] = []
    for v, grp in ep_df.groupby("view"):
        solved_grp = grp[grp["solved"]]
        sum_rows.append(
            {
                "agent": "wall",
                "view": int(v),
                "seed": 0,
                "success_rate": float(grp["solved"].mean()),
                "steps_to_goal": float(solved_grp["steps"].mean()) if not solved_grp.empty else float(max_steps),
                "path_efficiency": float(solved_grp["path_efficiency"].mean()) if not solved_grp.empty else 0.0,
                "revisit_rate": float(grp["revisit_rate"].mean()),
                "unique_cells_visited": float(grp["unique_cells"].mean()),
            }
        )
    return pd.DataFrame(sum_rows), ep_df