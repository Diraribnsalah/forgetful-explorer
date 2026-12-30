"""Web app backend. Run from the repo root: uvicorn app.server:app"""
import io, threading, zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from stable_baselines3.common.utils import set_random_seed

from src.agents import load_agent
from src.baselines import build_baseline, evaluate_baseline
from src.env.maze_env import DIRS, MazeEnv

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
MAX_STEPS = 300
LOCK = threading.Lock()  # models and the global random state are shared
app = FastAPI()


@lru_cache(maxsize=None)
def model(name, view, seed):
    with zipfile.ZipFile(ROOT / "runs_export.zip") as z:
        data = io.BytesIO(z.read(f"runs/models/{name}_v{view}_seed{seed}.zip"))
    env = MazeEnv(CFG, split="test", view_size=view)
    return load_agent(name, data, env, device="cpu")


def episode(name, view, seed, maze_seed, wipe_at):
    if name == "wall":
        env = MazeEnv(CFG, split="test", view_size=view)
        agent = build_baseline("wall_follower", seed=seed, cfg=CFG)
        agent.reset()
        obs, _ = env.reset(options={"maze_seed": maze_seed})
        maze = env.maze
    else:
        net = model(name, view, seed)
        env = net.get_env()
        env.set_options({"maze_seed": maze_seed})
        set_random_seed(seed)  # same request, same replay
        obs = env.reset()
        maze = env.get_attr("maze")[0]
    pos, path, bumps, state = tuple(maze.start), [list(maze.start)], [0], None
    for t in range(MAX_STEPS):
        if name == "wall":
            action = agent.act(obs)
            obs = env.step(action)[0]
        else:
            if t == wipe_at:
                state = None
            start = np.array([t == 0 or t == wipe_at])
            action, state = net.predict(obs, state=state, episode_start=start, deterministic=False)
            obs = env.step(action)[0]
            action = int(action[0])
        # tracked here because the vectorised env resets itself when done
        nxt = (pos[0] + DIRS[action][0], pos[1] + DIRS[action][1])
        ok = all(0 <= v < maze.grid_size for v in nxt) and maze.grid[nxt] == 0
        pos = nxt if ok else pos
        path.append([int(pos[0]), int(pos[1])])
        bumps.append(bumps[-1] + (not ok))
        if pos == tuple(maze.goal):
            break
    return maze, {"path": path, "bumps": bumps, "solved": pos == tuple(maze.goal)}


@app.get("/api/race")
def race(maze_seed: int = Query(20007, ge=20000, le=20099), view: int = Query(3, ge=3, le=7),
         seed: int = Query(0, ge=0, le=2), wipe_at: int = Query(-1, ge=-1, lt=MAX_STEPS)):
    view = view if view in (3, 5, 7) else 3
    runs = {}
    with LOCK:
        for name in ("basic", "stack", "lstm", "wall"):
            maze, runs[name] = episode(name, view, seed, maze_seed, wipe_at if name == "lstm" else -1)
    return {"grid": maze.grid.tolist(), "goal": [int(v) for v in maze.goal], "view": view, "runs": runs}


@app.get("/")
def index():
    return FileResponse(ROOT / "app/index.html")


@app.get("/api/maze")
def maze_info(maze_seed: int = Query(20007, ge=20000, le=20099)):
    env = MazeEnv(CFG, split="test", view_size=3)
    env.reset(options={"maze_seed": maze_seed})
    m = env.maze
    return {"grid": m.grid.tolist(), "start": [int(v) for v in m.start], "goal": [int(v) for v in m.goal]}


@lru_cache(maxsize=1)
def results_table():
    cols = ["success_rate", "steps_to_goal", "path_efficiency", "revisit_rate"]
    df = pd.read_csv(ROOT / "results/summary.csv")
    rows = df.groupby(["agent", "view"])[cols].mean().reset_index().to_dict("records")
    # The wall follower is not in summary.csv, so it is computed here (seed 0).
    for view in (3, 5, 7):
        with LOCK:
            r = evaluate_baseline(build_baseline("wall_follower", seed=0, cfg=CFG),
                                  MazeEnv(CFG, split="test", view_size=view), range(20000, 20100))
        rows.append({"agent": "wall", "view": view, **{c: r.get(c) for c in cols}})
    return rows


@app.get("/api/results")
def results():
    return results_table()


@app.get("/api/visits")
def visits(agent: str = Query(pattern="^(basic|stack|lstm)$"), view: int = Query(3, ge=3, le=7),
           seed: int = Query(0, ge=0, le=2), maze_seed: int = Query(20007, ge=20000, le=20099)):
    path = ROOT / f"results/visits/{agent}_v{view}_seed{seed}.npz"
    if not path.is_file():
        raise HTTPException(404, "no saved visits for this run")
    with np.load(path) as d:
        i = int(np.flatnonzero(d["maze_seeds"] == maze_seed)[0])
        return {"counts": d["visit_counts"][i].tolist(), "solved": bool(d["solved"][i])}
