"""Play vs AI: interactive POMDP maze challenge with Memory Trail & Strict Blind modes."""

from __future__ import annotations

import random
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agents import AGENT_NAMES
from src.env.maze import DIRS, FLOOR, WALL, Cell, Maze, maze_from_config
from ui.engine import extract_local_view, get_test_seeds, load_results_csvs
from ui.leaderboard import (
    compute_rank_title,
    compute_stars,
    get_maze_leaderboard,
    submit_score,
)
from ui.race_adapter import AGENT_META, run_wall_follower

# Strict blind view colors: 0=padding, 1=floor, 2=wall, 3=goal, 4=player
_OBS_COLORSCALE = [
    [0.00, "#0b101b"], [0.19, "#0b101b"],
    [0.20, "#e8ecf5"], [0.39, "#e8ecf5"],
    [0.40, "#313d59"], [0.59, "#313d59"],
    [0.60, "#ffd75e"], [0.79, "#ffd75e"],
    [0.80, "#ff6f91"], [1.00, "#ff6f91"],
]

# Memory trail colors (0=fog, 1=seen floor, 2=seen wall, 3=lit floor, 4=lit wall)
_TRAIL_COLORSCALE = [
    [0.00, "#0b101b"], [0.19, "#0b101b"],
    [0.20, "#222c42"], [0.39, "#222c42"],
    [0.40, "#313d59"], [0.59, "#313d59"],
    [0.60, "#e8ecf5"], [0.79, "#e8ecf5"],
    [0.80, "#64748b"], [1.00, "#64748b"],
]

_VISIT_COLORSCALE = [
    [0.00, "#1e2940"], [0.19, "#1e2940"],
    [0.20, "#38bdf8"],
    [0.45, "#fde047"],
    [0.70, "#fb923c"],
    [1.00, "#ef4444"],
]

_DIFFICULTY_ORDER = ["All", "Easy", "Medium", "Hard", "Nightmare"]


def _build_difficulty_buckets(
    test_seeds: list[int],
    episodes_df: pd.DataFrame | None,
) -> tuple[dict[str, list[int]], dict[int, int]]:
    buckets: dict[str, list[int]] = {k: [] for k in _DIFFICULTY_ORDER}
    buckets["All"] = list(test_seeds)
    opt_map: dict[int, int] = {}

    if episodes_df is None or episodes_df.empty or "shortest_path_length" not in episodes_df.columns:
        return {"All": list(test_seeds)}, opt_map

    uniq = episodes_df[["maze_seed", "shortest_path_length"]].dropna().drop_duplicates(subset=["maze_seed"])
    opt_map = {int(r.maze_seed): int(r.shortest_path_length) for r in uniq.itertuples(index=False)}
    lengths = pd.Series([opt_map[s] for s in test_seeds if s in opt_map], dtype=float)
    if lengths.empty or lengths.nunique() < 4:
        return {"All": list(test_seeds)}, opt_map

    q25, q55, q85 = lengths.quantile([0.25, 0.55, 0.85]).tolist()
    for s in test_seeds:
        l_star = opt_map.get(s)
        if l_star is None:
            continue
        if l_star <= q25:
            buckets["Easy"].append(s)
        elif l_star <= q55:
            buckets["Medium"].append(s)
        elif l_star <= q85:
            buckets["Hard"].append(s)
        else:
            buckets["Nightmare"].append(s)
    return {k: v for k, v in buckets.items() if v}, opt_map


def _get_daily_seed(test_seeds: list[int]) -> int:
    return test_seeds[date.today().toordinal() % len(test_seeds)]


def _mark_seen(seen: np.ndarray, pos: Cell, view_size: int) -> None:
    rad = view_size // 2
    n = seen.shape[0]
    r0, r1 = max(0, pos[0] - rad), min(n, pos[0] + rad + 1)
    c0, c1 = max(0, pos[1] - rad), min(n, pos[1] + rad + 1)
    seen[r0:r1, c0:c1] = True


def _reset_human_episode(
    maze_seed: int,
    view_size: int,
    cfg: dict[str, Any],
    sync_widgets: bool = False,
) -> None:
    maze = maze_from_config(int(maze_seed), cfg)
    n = maze.grid_size
    counts = np.zeros((n, n), dtype=np.uint16)
    counts[maze.start] = 1
    seen = np.zeros((n, n), dtype=bool)
    _mark_seen(seen, maze.start, int(view_size))

    st.session_state["human_maze_seed"] = int(maze_seed)
    st.session_state["human_view_size"] = int(view_size)
    st.session_state["human_pos"] = maze.start
    st.session_state["human_visited"] = {maze.start}
    st.session_state["human_seen"] = seen
    st.session_state["human_counts"] = counts
    st.session_state["human_steps"] = 0
    st.session_state["human_revisits"] = 0
    st.session_state["human_wall_hits"] = 0
    st.session_state["human_solved"] = False
    st.session_state["human_timeout"] = False
    st.session_state["human_reveal"] = False
    st.session_state["human_score_saved"] = False
    st.session_state["human_last_msg"] = "Find the gold goal marker using only your local field of view."
    if sync_widgets:
        st.session_state["human_seed_select"] = int(maze_seed)
        st.session_state["human_view_select"] = int(view_size)


def _cb_on_select(cfg: dict[str, Any]) -> None:
    _reset_human_episode(
        int(st.session_state["human_seed_select"]),
        int(st.session_state["human_view_select"]),
        cfg,
        sync_widgets=False,
    )


def _cb_on_difficulty(buckets: dict[str, list[int]], cfg: dict[str, Any]) -> None:
    tier = st.session_state["human_difficulty"]
    pool = buckets.get(tier, buckets["All"])
    cur = st.session_state.get("human_maze_seed")
    _reset_human_episode(cur if cur in pool else pool[0], int(st.session_state["human_view_select"]), cfg, sync_widgets=True)


def _cb_random(pool: list[int], cfg: dict[str, Any]) -> None:
    cur = st.session_state.get("human_maze_seed")
    choices = [s for s in pool if s != cur] or pool
    _reset_human_episode(random.choice(choices), int(st.session_state["human_view_select"]), cfg, sync_widgets=True)


def _cb_daily(daily_seed: int, cfg: dict[str, Any]) -> None:
    st.session_state["human_difficulty"] = "All"
    _reset_human_episode(daily_seed, int(st.session_state["human_view_select"]), cfg, sync_widgets=True)


def _step_human(action_idx: int, maze: Maze, view_size: int, max_steps: int) -> None:
    if st.session_state["human_solved"] or st.session_state["human_timeout"]:
        return

    pos: Cell = st.session_state["human_pos"]
    n = maze.grid_size
    dr, dc = DIRS[action_idx]
    nr, nc = pos[0] + dr, pos[1] + dc
    st.session_state["human_steps"] += 1

    if 0 <= nr < n and 0 <= nc < n and maze.grid[nr, nc] == FLOOR:
        new_pos = (nr, nc)
        st.session_state["human_pos"] = new_pos
        _mark_seen(st.session_state["human_seen"], new_pos, view_size)
        if new_pos in st.session_state["human_visited"]:
            st.session_state["human_revisits"] += 1
            st.session_state["human_last_msg"] = "Revisited cell — avoid looping back."
        else:
            st.session_state["human_visited"].add(new_pos)
            st.session_state["human_last_msg"] = "Explored a new corridor cell."
        st.session_state["human_counts"][new_pos] += 1

        if new_pos == maze.goal:
            st.session_state["human_solved"] = True
            st.session_state["human_reveal"] = True
            st.session_state["human_last_msg"] = "Goal reached! Full maze revealed."
    else:
        st.session_state["human_wall_hits"] += 1
        st.session_state["human_last_msg"] = "Wall bump — path blocked in that direction."

    if not st.session_state["human_solved"] and st.session_state["human_steps"] >= max_steps:
        st.session_state["human_timeout"] = True
        st.session_state["human_reveal"] = True
        st.session_state["human_last_msg"] = f"Step limit reached ({max_steps} steps)."


def _make_blind_view_fig(obs: np.ndarray, view_size: int) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=obs,
            colorscale=_OBS_COLORSCALE,
            zmin=0,
            zmax=4,
            showscale=False,
            hoverinfo="skip",
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=8, r=8, t=34, b=8),
        title=dict(text=f"Strict Blind View ({view_size}×{view_size})", x=0.5, font=dict(size=14, color="#e8ecf5")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, autorange="reversed", scaleanchor="x", scaleratio=1),
    )
    return fig


def _make_memory_trail_fig(maze: Maze, seen: np.ndarray, pos: Cell, view_size: int) -> go.Figure:
    n = maze.grid_size
    rad = view_size // 2
    z = np.zeros((n, n), dtype=float)
    for r in range(n):
        for c in range(n):
            in_view = abs(r - pos[0]) <= rad and abs(c - pos[1]) <= rad
            is_wall = maze.grid[r, c] == WALL
            if in_view:
                z[r, c] = 4.0 if is_wall else 3.0
            elif seen[r, c]:
                z[r, c] = 2.0 if is_wall else 1.0
            else:
                z[r, c] = 0.0

    fig = go.Figure(
        go.Heatmap(
            z=z,
            colorscale=_TRAIL_COLORSCALE,
            zmin=0,
            zmax=4,
            showscale=False,
            hoverinfo="skip",
            xgap=1,
            ygap=1,
        )
    )
    if abs(maze.goal[0] - pos[0]) <= rad and abs(maze.goal[1] - pos[1]) <= rad:
        fig.add_trace(
            go.Scatter(
                x=[maze.goal[1]],
                y=[maze.goal[0]],
                mode="markers",
                marker=dict(size=16, color="#ffd75e", symbol="diamond"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[pos[1]],
            y=[pos[0]],
            mode="markers",
            marker=dict(size=16, color="#ff6f91", line=dict(color="#ffffff", width=2)),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=8, r=8, t=34, b=8),
        title=dict(text=f"Memory Trail View ({view_size}×{view_size})", x=0.5, xanchor="center", font=dict(size=14, color="#e8ecf5")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, n - 0.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[n - 0.5, -0.5], scaleanchor="x", scaleratio=1),
    )
    return fig


def _make_full_reveal_fig(maze: Maze, counts: np.ndarray, pos: Cell, view_size: int) -> go.Figure:
    n = maze.grid_size
    z_display = np.clip(counts.astype(float), 0.0, 5.0)
    z_display[maze.grid == WALL] = np.nan

    text = np.empty((n, n), dtype=object)
    for r in range(n):
        for c in range(n):
            text[r, c] = "" if maze.grid[r, c] == WALL else (str(int(counts[r, c])) if counts[r, c] > 0 else "")

    fig = go.Figure(
        go.Heatmap(
            z=z_display,
            colorscale=_VISIT_COLORSCALE,
            zmin=0,
            zmax=5,
            showscale=False,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=10, color="#0b101b"),
            xgap=1,
            ygap=1,
        )
    )
    if maze.shortest_path:
        fig.add_trace(
            go.Scatter(
                x=[p[1] for p in maze.shortest_path],
                y=[p[0] for p in maze.shortest_path],
                mode="lines",
                line=dict(color="#34d399", width=3, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    rad = view_size // 2
    fig.add_shape(
        type="rect",
        x0=max(-0.5, pos[1] - rad - 0.5),
        x1=min(n - 0.5, pos[1] + rad + 0.5),
        y0=max(-0.5, pos[0] - rad - 0.5),
        y1=min(n - 0.5, pos[0] + rad + 0.5),
        line=dict(color="#ff6f91", width=2),
        fillcolor="rgba(255, 111, 145, 0.08)",
    )
    fig.add_trace(
        go.Scatter(
            x=[maze.start[1]], y=[maze.start[0]], mode="markers+text",
            marker=dict(size=16, color="#10b981", symbol="square"),
            text=["S"], textfont=dict(color="white", size=10), hoverinfo="skip", showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[maze.goal[1]], y=[maze.goal[0]], mode="markers+text",
            marker=dict(size=18, color="#ffd75e", symbol="diamond"),
            text=["G"], textfont=dict(color="#0b101b", size=9), hoverinfo="skip", showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pos[1]], y=[pos[0]], mode="markers",
            marker=dict(size=15, color="#ff6f91", line=dict(color="white", width=2)),
            hoverinfo="skip", showlegend=False,
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=8, r=8, t=34, b=8),
        title=dict(text="Full Maze Reveal & Visit Heatmap", x=0.5, font=dict(size=14, color="#e8ecf5")),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, n - 0.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[n - 0.5, -0.5], scaleanchor="x", scaleratio=1),
    )
    return fig


def _render_agent_benchmark(
    maze: Maze,
    view_size: int,
    max_steps: int,
    human_steps: int,
    human_rev_rate: float,
    human_solved: bool,
    episodes_df: pd.DataFrame | None,
) -> None:
    st.markdown(f"#### Comparison on Maze #{maze.seed} ({view_size}×{view_size})")
    wf = run_wall_follower(maze, max_steps=max_steps)
    wf_eff = (maze.shortest_path_length / wf["steps"]) if (wf["solved"] and wf["steps"] > 0) else 0.0

    rows: list[dict[str, Any]] = [
        {
            "Explorer": "You (Human)",
            "Solve Rate": "Solved" if human_solved else "In progress",
            "Steps": f"{human_steps}",
            "Revisit Rate": f"{human_rev_rate:.2f}",
            "Efficiency": f"{maze.shortest_path_length / human_steps:.2f}" if (human_solved and human_steps > 0) else "-",
        },
        {
            "Explorer": "Optimal BFS (L*)",
            "Solve Rate": "100%",
            "Steps": f"{maze.shortest_path_length}",
            "Revisit Rate": "0.00",
            "Efficiency": "1.00",
        },
        {
            "Explorer": "Wall follower",
            "Solve Rate": "100%" if wf["solved"] else "0%",
            "Steps": f"{wf['steps']}",
            "Revisit Rate": f"{wf['revisit_rate']:.2f}",
            "Efficiency": f"{wf_eff:.2f}",
        },
    ]

    if episodes_df is not None and not episodes_df.empty:
        sub = episodes_df[(episodes_df["maze_seed"] == maze.seed) & (episodes_df["view"] == view_size)]
        for agent in AGENT_NAMES:
            a_sub = sub[sub["agent"].astype(str).str.lower() == agent]
            if a_sub.empty:
                continue
            solve_pct = a_sub["solved"].astype(bool).mean() * 100.0
            solved_only = a_sub[a_sub["solved"].astype(bool)]
            eff = (maze.shortest_path_length / solved_only["steps"]).mean() if not solved_only.empty else 0.0
            rows.append(
                {
                    "Explorer": AGENT_META[agent]["label"],
                    "Solve Rate": f"{solve_pct:.0f}%",
                    "Steps": f"{a_sub['steps'].mean():.1f}",
                    "Revisit Rate": f"{a_sub['revisit_rate'].mean():.2f}",
                    "Efficiency": f"{eff:.2f}" if eff > 0 else "0.00",
                }
            )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_human_tab(cfg: dict[str, Any]) -> None:
    _, episodes_df = load_results_csvs()
    test_seeds = get_test_seeds(cfg)
    buckets, opt_map = _build_difficulty_buckets(test_seeds, episodes_df)
    daily_seed = _get_daily_seed(test_seeds)
    allowed_views = cfg.get("observation", {}).get("allowed_views", [3, 5, 7])
    max_steps = int(cfg.get("maze", {}).get("max_steps", 300))

    if "human_difficulty" not in st.session_state or st.session_state["human_difficulty"] not in buckets:
        st.session_state["human_difficulty"] = "All"
    if "human_maze_seed" not in st.session_state:
        _reset_human_episode(daily_seed, allowed_views[0], cfg, sync_widgets=True)

    active_tier = st.session_state["human_difficulty"]
    tier_seeds = buckets.get(active_tier, test_seeds)
    if st.session_state.get("human_seed_select") not in tier_seeds:
        _reset_human_episode(tier_seeds[0], int(st.session_state.get("human_view_select", allowed_views[0])), cfg, sync_widgets=True)
    if st.session_state.get("human_view_select") not in allowed_views:
        st.session_state["human_view_select"] = allowed_views[0]

    st.subheader("Play the Fog — Human vs AI")
    st.caption(
        "Navigate an unseen maze with limited vision. Switch between Memory Trail and Strict Blind mode, "
        "then compare your run against all four agents."
    )

    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns([1.0, 1.35, 0.85, 0.95, 0.95, 0.9])
        c1.selectbox("Difficulty", options=list(buckets.keys()), key="human_difficulty", on_change=_cb_on_difficulty, args=(buckets, cfg))
        c2.selectbox(
            "Maze",
            options=tier_seeds,
            key="human_seed_select",
            format_func=lambda s: (
                f"#{s} · L*={opt_map[s]}" + (" (Daily)" if s == daily_seed else "")
                if s in opt_map
                else f"#{s}" + (" (Daily)" if s == daily_seed else "")
            ),
            on_change=_cb_on_select,
            args=(cfg,),
        )
        c3.selectbox("Vision", options=allowed_views, key="human_view_select", format_func=lambda v: f"{v}×{v}", on_change=_cb_on_select, args=(cfg,))
        c4.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        c4.button("Daily", icon=":material/today:", use_container_width=True, on_click=_cb_daily, args=(daily_seed, cfg))
        c5.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        c5.button("Random", icon=":material/shuffle:", use_container_width=True, on_click=_cb_random, args=(tier_seeds, cfg))
        c6.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        c6.button(
            "Restart",
            icon=":material/refresh:",
            use_container_width=True,
            on_click=_reset_human_episode,
            args=(st.session_state["human_maze_seed"], st.session_state["human_view_size"], cfg, False),
        )

    maze = maze_from_config(st.session_state["human_maze_seed"], cfg)
    view_size = st.session_state["human_view_size"]
    pos = st.session_state["human_pos"]
    steps = st.session_state["human_steps"]
    revisits = st.session_state["human_revisits"]
    wall_hits = st.session_state["human_wall_hits"]
    solved = st.session_state["human_solved"]
    timeout = st.session_state["human_timeout"]
    rev_rate = (revisits / steps) if steps > 0 else 0.0

    blind_mode = st.toggle(
        "Strict Blind Mode (hide previously seen corridors — true POMDP)",
        value=False,
        key="human_blind_mode",
    )

    if solved:
        stars = compute_stars(True, steps, maze.shortest_path_length)
        title = compute_rank_title(True, steps, maze.shortest_path_length, rev_rate, wall_hits)
        eff = maze.shortest_path_length / steps if steps > 0 else 0.0
        st.success(
            f"Solved Maze #{maze.seed} in **{steps} steps** · Rating: **{stars}/3** ({title}) · "
            f"Optimal L*={maze.shortest_path_length} · Efficiency={eff:.2f}",
            icon=":material/check_circle:",
        )
        if not st.session_state.get("human_score_saved", False):
            with st.form("save_human_score_form", clear_on_submit=False):
                fc1, fc2 = st.columns([2.2, 1.0])
                player_name = fc1.text_input(
                    "Save your score to the leaderboard",
                    value=st.session_state.get("player_nickname", ""),
                    max_chars=24,
                    placeholder="Enter nickname...",
                )
                fc2.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
                if fc2.form_submit_button("Save Score", icon=":material/save:", type="primary", use_container_width=True):
                    try:
                        submit_score(
                            player_name=player_name,
                            maze_seed=maze.seed,
                            view_size=view_size,
                            solved=True,
                            steps=steps,
                            optimal_len=maze.shortest_path_length,
                            revisit_rate=rev_rate,
                            wall_hits=wall_hits,
                            blind_mode=blind_mode,
                        )
                        st.session_state["player_nickname"] = player_name.strip()
                        st.session_state["human_score_saved"] = True
                        st.toast("Score saved to leaderboard.", icon=":material/check_circle:")
                        st.rerun()
                    except ValueError as exc:
                        st.warning(str(exc))
    elif timeout:
        st.error(f"Out of steps ({max_steps} limit). Inspect the full maze reveal on the right.", icon=":material/error:")
    else:
        st.info(
            f"**Pink** = You · **Gold** = Goal · **Light** = Open corridor  |  {st.session_state['human_last_msg']}",
            icon=":material/info:",
        )

    left, right = st.columns([1.05, 1.0])
    with left:
        with st.container(border=True):
            if blind_mode:
                obs = extract_local_view(maze, pos, view_size, cfg)
                fig_play = _make_blind_view_fig(obs, view_size)
            else:
                fig_play = _make_memory_trail_fig(maze, st.session_state["human_seen"], pos, view_size)

            st.plotly_chart(fig_play, use_container_width=True, config={"displayModeBar": False}, key="human_play_plot")

            disabled = solved or timeout
            _, r1b, _ = st.columns([1, 1, 1])
            if r1b.button("Up", icon=":material/keyboard_arrow_up:", use_container_width=True, disabled=disabled):
                _step_human(0, maze, view_size, max_steps)
                st.rerun()

            r2a, r2b, r2c = st.columns([1, 1, 1])
            if r2a.button("Left", icon=":material/keyboard_arrow_left:", use_container_width=True, disabled=disabled):
                _step_human(2, maze, view_size, max_steps)
                st.rerun()
            if r2b.button("Down", icon=":material/keyboard_arrow_down:", use_container_width=True, disabled=disabled):
                _step_human(1, maze, view_size, max_steps)
                st.rerun()
            if r2c.button("Right", icon=":material/keyboard_arrow_right:", use_container_width=True, disabled=disabled):
                _step_human(3, maze, view_size, max_steps)
                st.rerun()

    with right:
        with st.container(border=True):
            k1, k2, k3, k4 = st.columns([1.25, 1.0, 1.0, 1.0])
            k1.metric(f"Steps / {max_steps}", f"{steps}") 
            k2.metric("Explored", f"{len(st.session_state['human_visited'])}")
            k3.metric("Revisit", f"{rev_rate:.2f}")
            k4.metric("Bumps", f"{wall_hits}")

            reveal = st.toggle("Give up / Reveal full maze", value=st.session_state["human_reveal"])
            st.session_state["human_reveal"] = reveal

            if reveal:
                st.plotly_chart(
                    _make_full_reveal_fig(maze, st.session_state["human_counts"], pos, view_size),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key="human_reveal_plot",
                )
            else:
                st.markdown(
                    """
                    <div style="height:320px;display:flex;align-items:center;justify-content:center;
                                border:1px dashed #3b4969;border-radius:10px;color:#94a3b8;
                                text-align:center;padding:24px;background:#0b101b;">
                        <div>
                            <div style="font-weight:700;font-size:15px;color:#e8ecf5;margin-bottom:6px;">
                                Fog of War Active
                            </div>
                            Reach the goal — or toggle <i>Reveal full maze</i> above —
                            to inspect your visitation heatmap and the optimal BFS path.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()
    b_col, lb_col = st.columns([1.15, 1.0])
    with b_col:
        _render_agent_benchmark(maze, view_size, max_steps, steps, rev_rate, solved, episodes_df)
    with lb_col:
        st.markdown(f"#### Top Humans on Maze #{maze.seed} ({view_size}×{view_size})")
        maze_lb = get_maze_leaderboard(maze.seed, view_size, limit=10)
        if maze_lb.empty:
            st.caption("No scores recorded for this maze yet.")
        else:
            st.dataframe(maze_lb, use_container_width=True, hide_index=True)