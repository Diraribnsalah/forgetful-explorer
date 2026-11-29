"""Tests for src/env/maze.py (Stage 2). Run from the repo root: pytest tests/test_maze.py

Settings come from configs/base.yaml, so the tests check the mazes the
experiments will actually use (train, validation and test splits).
"""

import dataclasses
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.maze import FLOOR, WALL, generate_maze, is_perfect, maze_from_config, split_seeds  # noqa: E402

SPLITS = ("train", "val", "test")


@pytest.fixture(scope="module")
def cfg():
    """The parsed configs/base.yaml."""
    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def all_mazes(cfg):
    """Every maze of every split, generated once and shared by all tests."""
    return {name: [maze_from_config(s, cfg) for s in split_seeds(cfg, name)] for name in SPLITS}


@pytest.fixture(params=SPLITS)
def split_mazes(request, all_mazes):
    """Runs a test once per split (train, val, test)."""
    return all_mazes[request.param]


# ---------------------------------------------------------------- reproducibility
def test_same_seed_same_maze_and_independent_of_global_rng():
    """Same seed -> identical maze, even if global random state differs; other seeds differ."""
    random.seed(1); np.random.seed(1)
    a = generate_maze(42)
    random.seed(2); np.random.seed(2)
    b = generate_maze(42)
    assert np.array_equal(a.grid, b.grid)
    assert (a.start, a.goal, a.shortest_path) == (b.start, b.goal, b.shortest_path)
    assert len({generate_maze(s).grid.tobytes() for s in range(100)}) > 95


# --------------------------------------------------------------------- structure
def test_mazes_are_perfect_with_wall_border(split_mazes):
    """Floor is one connected tree (so solvable); border is wall; only raw values 0/1."""
    for m in split_mazes:
        g = m.grid
        assert is_perfect(m), f"seed {m.seed}: not a perfect maze"
        assert set(np.unique(g)) <= {FLOOR, WALL}, f"seed {m.seed}"
        assert (g[[0, -1]] == WALL).all() and (g[:, [0, -1]] == WALL).all(), f"seed {m.seed}"
        assert (g[1:-1:2, 1:-1:2] == FLOOR).all(), f"seed {m.seed}: some rooms were never carved"


# --------------------------------------------------------------- start and goal
def test_start_and_goal_rules(cfg, split_mazes):
    """Fixed start; goal is a room on floor, not the start, >= min distance, no fallback."""
    start = tuple(cfg["maze"]["start"])
    min_len = cfg["maze"]["min_goal_path_length"]
    for m in split_mazes:
        assert m.start == start and all(v % 2 == 1 for v in start), f"seed {m.seed}"
        assert m.goal != m.start and m.grid[m.goal] == FLOOR, f"seed {m.seed}"
        assert m.goal[0] % 2 == 1 and m.goal[1] % 2 == 1, f"seed {m.seed}: goal not a room"
        assert m.shortest_path_length >= min_len, f"seed {m.seed}"
        assert not m.used_fallback, f"seed {m.seed}: fallback goal used"
    assert len({m.goal for m in split_mazes}) > 10        # goals really vary


def test_shortest_path_is_valid(cfg, split_mazes):
    """Path runs start -> goal in single steps on floor, no repeats; even length, fits the limit."""
    max_steps = 2 * (cfg["maze"]["logical_size"] ** 2 - 1)
    for m in split_mazes:
        p = m.shortest_path
        assert p[0] == m.start and p[-1] == m.goal, f"seed {m.seed}"
        assert len(set(p)) == len(p) and all(m.grid[c] == FLOOR for c in p), f"seed {m.seed}"
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(p, p[1:])), f"seed {m.seed}"
        assert m.shortest_path_length == len(p) - 1
        assert m.shortest_path_length % 2 == 0 and m.shortest_path_length <= max_steps
    assert max(m.shortest_path_length for m in split_mazes) * 2 < cfg["maze"]["max_steps"]


# ------------------------------------------------------------------ seed splits
def test_splits_are_disjoint_and_consistent(cfg, all_mazes):
    """No shared seeds or layouts across splits; n_val_mazes matches the validation range."""
    seeds = {n: set(split_seeds(cfg, n)) for n in SPLITS}
    layouts = {n: {(m.grid.tobytes(), m.goal) for m in ms} for n, ms in all_mazes.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (seeds[a] & seeds[b]), f"{a} and {b} share seeds"
        assert not (layouts[a] & layouts[b]), f"{a} and {b} share a maze"
    assert len(seeds["val"]) == cfg["training"]["n_val_mazes"]


# ------------------------------------------------------------------ special cases
def test_fallback_and_fixed_goal_modes():
    """Impossible threshold -> farthest-room fallback flagged; fixed mode uses the given goal."""
    m = generate_maze(0, min_goal_path_length=999)
    assert m.used_fallback and m.goal != m.start and is_perfect(m)
    assert generate_maze(3, goal_mode="fixed", fixed_goal=(13, 13)).goal == (13, 13)


@pytest.mark.parametrize("kwargs", [
    {"goal_mode": "fixed"},                          # missing fixed_goal
    {"goal_mode": "fixed", "fixed_goal": (2, 2)},    # goal on a wall
    {"goal_mode": "randm"},                          # typo
    {"grid_size": 14},                               # even grid
    {"start": (2, 1)},                               # start not on a room
    {"start": (15, 1)},                              # start outside the grid
])
def test_invalid_inputs_raise(kwargs):
    """Bad settings fail loudly instead of producing a broken maze."""
    with pytest.raises(ValueError):
        generate_maze(1, **kwargs)


def test_maze_is_read_only():
    """Neither the grid contents nor the Maze fields can be modified."""
    m = generate_maze(1)
    with pytest.raises(ValueError):
        m.grid[1, 1] = WALL
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.goal = (1, 1)