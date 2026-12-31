"""Persistent SQLite leaderboard and player ratings for The Forgetful Explorer."""

from __future__ import annotations

import contextlib
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ui.engine import resolve_path


def _db_path():
    path = resolve_path("results/leaderboard.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    return sqlite3.connect(str(_db_path()), timeout=10)


def init_db() -> None:
    with contextlib.closing(_connect()) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    player_name TEXT NOT NULL,
                    maze_seed INTEGER NOT NULL,
                    view_size INTEGER NOT NULL,
                    blind_mode INTEGER NOT NULL DEFAULT 0,
                    solved INTEGER NOT NULL,
                    steps INTEGER NOT NULL,
                    optimal_len INTEGER NOT NULL,
                    efficiency REAL NOT NULL,
                    revisit_rate REAL NOT NULL,
                    wall_hits INTEGER NOT NULL,
                    stars INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(scores)").fetchall()}
            if "blind_mode" not in cols:
                conn.execute("ALTER TABLE scores ADD COLUMN blind_mode INTEGER NOT NULL DEFAULT 0")


def compute_stars(solved: bool, steps: int, optimal_len: int) -> int:
    if not solved or steps <= 0:
        return 0
    eff = optimal_len / steps
    if eff >= 0.70:
        return 3
    if eff >= 0.40:
        return 2
    return 1


def compute_rank_title(
    solved: bool,
    steps: int,
    optimal_len: int,
    revisit_rate: float,
    wall_hits: int,
) -> str:
    if not solved:
        return "Unfinished"
    eff = optimal_len / steps if steps > 0 else 0.0
    if eff >= 0.85 and wall_hits == 0:
        return "Human Oracle"
    if eff >= 0.70:
        return "Memory Master"
    if revisit_rate <= 0.15:
        return "Clean Pathfinder"
    if wall_hits == 0:
        return "Zero-Bump Navigator"
    return "Fog Survivor"


def submit_score(
    player_name: str,
    maze_seed: int,
    view_size: int,
    solved: bool,
    steps: int,
    optimal_len: int,
    revisit_rate: float,
    wall_hits: int,
    blind_mode: bool = False,
) -> int:
    init_db()
    clean_name = " ".join(player_name.strip().split())[:24]
    if not clean_name:
        raise ValueError("Please enter a player nickname.")

    eff = (optimal_len / steps) if (solved and steps > 0) else 0.0
    stars = compute_stars(solved, steps, optimal_len)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with contextlib.closing(_connect()) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO scores (
                    player_name, maze_seed, view_size, blind_mode, solved, steps,
                    optimal_len, efficiency, revisit_rate, wall_hits, stars, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    int(maze_seed),
                    int(view_size),
                    int(bool(blind_mode)),
                    int(bool(solved)),
                    int(steps),
                    int(optimal_len),
                    float(eff),
                    float(revisit_rate),
                    int(wall_hits),
                    int(stars),
                    ts,
                ),
            )
            return int(cur.lastrowid or 0)


def get_maze_leaderboard(maze_seed: int, view_size: int, limit: int = 12) -> pd.DataFrame:
    init_db()
    query = """
        SELECT player_name, blind_mode, solved, steps, efficiency, revisit_rate, wall_hits, stars
        FROM scores
        WHERE maze_seed = ? AND view_size = ?
        ORDER BY solved DESC, steps ASC, revisit_rate ASC, wall_hits ASC, created_at ASC
        LIMIT ?
    """
    with contextlib.closing(_connect()) as conn:
        df = pd.read_sql_query(query, conn, params=(int(maze_seed), int(view_size), int(limit)))

    if df.empty:
        return df

    df.insert(0, "Rank", range(1, len(df) + 1))
    df["Mode"] = df["blind_mode"].apply(lambda b: "Strict Blind" if int(b) == 1 else "Memory Trail")
    df["Rating"] = df["stars"].apply(lambda s: f"{int(s)} / 3")
    df["Efficiency"] = df["efficiency"].apply(lambda v: f"{float(v):.2f}")
    df["Revisit"] = df["revisit_rate"].apply(lambda v: f"{float(v):.2f}")
    return df[["Rank", "player_name", "Mode", "steps", "Efficiency", "Revisit", "wall_hits", "Rating"]].rename(
        columns={"player_name": "Player", "steps": "Steps", "wall_hits": "Bumps"}
    )


def get_global_leaderboard(limit: int = 25) -> pd.DataFrame:
    init_db()
    query = """
        SELECT
            player_name AS Player,
            SUM(solved) AS Solved,
            COUNT(*) AS Runs,
            SUM(stars) AS Points,
            AVG(CASE WHEN solved = 1 THEN efficiency END) AS Avg_Eff,
            AVG(revisit_rate) AS Avg_Rev
        FROM scores
        GROUP BY player_name
        ORDER BY Points DESC, Solved DESC, Avg_Eff DESC, Avg_Rev ASC
        LIMIT ?
    """
    with contextlib.closing(_connect()) as conn:
        df = pd.read_sql_query(query, conn, params=(int(limit),))

    if df.empty:
        return df

    df.insert(0, "Rank", range(1, len(df) + 1))
    df["Avg Efficiency"] = df["Avg_Eff"].apply(lambda v: f"{float(v):.2f}" if pd.notna(v) else "-")
    df["Avg Revisit"] = df["Avg_Rev"].apply(lambda v: f"{float(v):.2f}")
    return df[["Rank", "Player", "Solved", "Runs", "Points", "Avg Efficiency", "Avg Revisit"]]


def get_platform_stats() -> dict[str, Any]:
    init_db()
    with contextlib.closing(_connect()) as conn:
        row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(solved), 0), COUNT(DISTINCT player_name) FROM scores"
        ).fetchone()
    total_runs, total_solved, unique_players = row or (0, 0, 0)
    return {
        "total_runs": int(total_runs),
        "total_solved": int(total_solved),
        "unique_players": int(unique_players),
    }