"""Evaluate the random agent and the wall follower on the test mazes.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import build_baseline, evaluate_baseline  # noqa: E402
from src.env.maze_env import MazeEnv  # noqa: E402

cfg = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
rows = []
for name in ("random", "wall_follower"):
    for view in (3, 5, 7):
        env = MazeEnv(cfg, split="test", view_size=view)
        metrics = evaluate_baseline(build_baseline(name, seed=0, cfg=cfg), env, range(20000, 20100))
        rows.append({"agent": name, "view": view, "seed": 0, **metrics})
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results/baselines.csv", index=False)
print(table.to_string(index=False))
