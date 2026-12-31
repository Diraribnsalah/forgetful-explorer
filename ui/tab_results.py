"""Results & Analysis Lab: scaling across views, survivorship bias, and visit heatmaps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.env.maze import WALL, maze_from_config
from ui.engine import get_test_seeds, load_results_csvs, resolve_path
from ui.race_adapter import AGENT_META, compute_wall_follower_benchmark, run_race_bundle

_METRIC_LABELS = {
    "success_rate": ("Success Rate", True),
    "steps_to_goal": ("Steps to Goal (Solved Only)", False),
    "path_efficiency": ("Path Efficiency", True),
    "revisit_rate": ("Revisit Rate", True),
}

_PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(23,31,48,0.65)",
    font=dict(color="#e8ecf5"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)


def _make_scaling_chart(df: pd.DataFrame, metric: str, include_wall: bool) -> go.Figure:
    label, is_pct = _METRIC_LABELS[metric]
    order = ["basic", "stack", "lstm"] + (["wall"] if include_wall else [])
    views = sorted(int(v) for v in df["view"].unique())

    fig = go.Figure()
    for agent in order:
        sub = df[df["agent"].str.lower() == agent]
        if sub.empty:
            continue
        means, stds = [], []
        for v in views:
            vals = sub[sub["view"] == v][metric].dropna()
            means.append(float(vals.mean()) if not vals.empty else 0.0)
            stds.append(float(vals.std(ddof=0)) if len(vals) > 1 else 0.0)

        meta = AGENT_META[agent]
        text_vals = [f"{m * 100:.1f}%" if is_pct else f"{m:.1f}" for m in means]
        fig.add_trace(
            go.Bar(
                name=meta["label"],
                x=[f"{v}×{v}" for v in views],
                y=[m * 100.0 if is_pct else m for m in means],
                error_y=dict(
                    type="data",
                    array=[s * 100.0 if is_pct else s for s in stds],
                    visible=agent != "wall",
                    color="#cbd5e1",
                    thickness=1.4,
                ),
                marker_color=meta["color"],
                text=text_vals,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#0b101b", size=11),
            )
        )

    fig.update_layout(
        **_PLOT_LAYOUT,
        barmode="group",
        height=390,
        margin=dict(l=16, r=16, t=42, b=20),
        yaxis=dict(
            title=f"{label} (%)" if is_pct else label,
            range=[0, 108] if is_pct else None,
            gridcolor="rgba(148,163,184,0.16)",
        ),
        xaxis=dict(title="Observation Window"),
    )
    return fig


def _make_survivorship_chart(ep_df: pd.DataFrame) -> go.Figure:
    order = ["basic", "stack", "lstm"]
    solved_means, all_means = [], []
    labels = [AGENT_META[a]["label"] for a in order]
    for a in order:
        sub = ep_df[ep_df["agent"].str.lower() == a]
        solved_only = sub[sub["solved"].astype(bool)]
        solved_means.append(float(solved_only["steps"].mean()) if not solved_only.empty else 0.0)
        all_means.append(float(sub["steps"].mean()) if not sub.empty else 0.0)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Solved Only (Biased)",
            x=labels,
            y=solved_means,
            marker_color="#64748b",
            text=[f"{v:.1f}" for v in solved_means],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=11),
        )
    )
    fig.add_trace(
        go.Bar(
            name="All Episodes incl. Timeouts (True Cost)",
            x=labels,
            y=all_means,
            marker_color="#4fd1c5",
            text=[f"{v:.1f}" for v in all_means],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#0b101b", size=11),
        )
    )
    fig.update_layout(
        **_PLOT_LAYOUT,
        barmode="group",
        height=340,
        margin=dict(l=14, r=14, t=42, b=20),
        yaxis=dict(title="Mean Steps", gridcolor="rgba(148,163,184,0.16)"),
    )
    return fig


def _make_difficulty_curve(ep_df: pd.DataFrame) -> go.Figure:
    df = ep_df.copy()
    df["bin"] = pd.qcut(df["shortest_path_length"], q=4, duplicates="drop")
    bins = sorted(df["bin"].dropna().unique())
    bin_labels = [f"L* {int(b.left)}–{int(b.right)}" for b in bins]

    fig = go.Figure()
    for agent in ("basic", "stack", "lstm"):
        sub = df[df["agent"].str.lower() == agent]
        rates = [
            float(sub[sub["bin"] == b]["solved"].astype(bool).mean() * 100.0) if not sub[sub["bin"] == b].empty else 0.0
            for b in bins
        ]
        meta = AGENT_META[agent]
        fig.add_trace(
            go.Scatter(
                name=meta["label"],
                x=bin_labels,
                y=rates,
                mode="lines+markers",
                line=dict(color=meta["color"], width=3),
                marker=dict(size=8),
            )
        )
    fig.update_layout(
        **_PLOT_LAYOUT,
        height=340,
        margin=dict(l=14, r=14, t=42, b=20),
        yaxis=dict(title="Solve Rate (%)", range=[0, 105], gridcolor="rgba(148,163,184,0.16)"),
        xaxis=dict(title="Maze Difficulty Quartile"),
    )
    return fig


def _make_visit_heatmap(maze_seed: int, counts: list[list[int]], cfg: dict[str, Any], title: str) -> go.Figure:
    maze = maze_from_config(maze_seed, cfg)
    n = maze.grid_size
    arr = np.asarray(counts, dtype=float)
    z = np.where(maze.grid == WALL, np.nan, arr)
    max_v = max(1.0, float(np.nanmax(z)))

    text = np.empty((n, n), dtype=object)
    for r in range(n):
        for c in range(n):
            text[r, c] = "" if maze.grid[r, c] == WALL else (str(int(arr[r, c])) if arr[r, c] > 0 else "")

    fig = go.Figure(
        go.Heatmap(
            z=z,
            zmin=0,
            zmax=max_v,
            colorscale=[[0.0, "#1e2940"], [0.15, "#38bdf8"], [0.5, "#fde047"], [0.8, "#fb923c"], [1.0, "#ef4444"]],
            showscale=True,
            colorbar=dict(title="Visits", tickfont=dict(color="#e8ecf5")),
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=10, color="#0b101b"),
            xgap=1,
            ygap=1,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[maze.start[1]], y=[maze.start[0]], mode="markers+text",
            marker=dict(size=16, color="#2563eb", symbol="square"),
            text=["S"], textfont=dict(color="white", size=10), hoverinfo="skip", showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[maze.goal[1]], y=[maze.goal[0]], mode="markers+text",
            marker=dict(size=18, color="#16a34a", symbol="diamond"),
            text=["G"], textfont=dict(color="white", size=9), hoverinfo="skip", showlegend=False,
        )
    )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text=title, x=0.5, font=dict(size=14, color="#e8ecf5")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, n - 0.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[n - 0.5, -0.5], scaleanchor="x", scaleratio=1),
    )
    return fig


def render_results_tab(cfg: dict[str, Any]) -> None:
    summary_df, episodes_df = load_results_csvs()
    if summary_df is None or episodes_df is None:
        st.warning("Evaluation CSV files (`results/summary.csv` and `results/episodes.csv`) were not found.")
        return

    wf_sum, _ = compute_wall_follower_benchmark(cfg)
    full_summary = pd.concat([summary_df, wf_sum], ignore_index=True)

    st.subheader("Results & Survivorship Bias Lab")
    st.caption("Means over 3 training seeds across 100 unseen test mazes (Wall follower uses 1 deterministic run).")

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    for col, key in zip((k1, k2, k3, k4), ("basic", "stack", "lstm", "wall")):
        sub = full_summary[full_summary["agent"].str.lower() == key]
        sr = sub["success_rate"].mean() * 100.0
        rv = sub["revisit_rate"].mean()
        col.metric(f"{AGENT_META[key]['label']} Solve Rate", f"{sr:.1f}%", delta=f"Revisit {rv:.2f}", delta_color="off")

    with st.container(border=True):
        c1, c2 = st.columns([1.8, 1.0])
        metric = c1.selectbox(
            "Measure",
            options=list(_METRIC_LABELS.keys()),
            format_func=lambda k: _METRIC_LABELS[k][0],
            key="res_metric",
        )
        include_wall = c2.toggle("Include Wall Follower baseline", value=True, key="res_inc_wall")
        st.plotly_chart(
            _make_scaling_chart(full_summary, metric, include_wall),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.markdown("#### Survivorship Bias & Difficulty Scaling")
    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True):
            st.caption("Why 'Steps to Goal' on solved mazes alone can mislead:")
            st.plotly_chart(_make_survivorship_chart(episodes_df), use_container_width=True, config={"displayModeBar": False})
    with s2:
        with st.container(border=True):
            st.caption("Solve rate as shortest-path length L* increases:")
            st.plotly_chart(_make_difficulty_curve(episodes_df), use_container_width=True, config={"displayModeBar": False})

    st.divider()
    st.markdown("#### Visit Heatmap Inspector")
    test_seeds = get_test_seeds(cfg)
    allowed_views = cfg.get("observation", {}).get("allowed_views", [3, 5, 7])
    models_dir = resolve_path(cfg["paths"]["models_dir"])

    h1, h2, h3, h4 = st.columns(4)
    h_agent = h1.selectbox("Agent", ["basic", "stack", "lstm", "wall"], format_func=lambda k: AGENT_META[k]["label"], key="hm_agent")
    h_view = int(h2.selectbox("View", allowed_views, format_func=lambda v: f"{v}×{v}", key="hm_view"))
    h_seed = int(h3.selectbox("Seed", [0, 1, 2], key="hm_seed"))
    h_maze = int(h4.selectbox("Maze", test_seeds, index=test_seeds.index(20084) if 20084 in test_seeds else 0, format_func=lambda s: f"#{s}", key="hm_maze"))

    if (models_dir / f"lstm_v{h_view}_seed{h_seed}.zip").is_file():
        bundle = run_race_bundle(cfg, h_view, h_seed, h_maze)
        run = bundle["runs"][h_agent]
        status_txt = "Solved" if run["solved"] else "Timeout"
        left_hm, right_hm = st.columns([1.1, 1.0])
        with left_hm:
            st.plotly_chart(
                _make_visit_heatmap(h_maze, run["counts"], cfg, f"{AGENT_META[h_agent]['label']} on Maze #{h_maze} ({status_txt})"),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with right_hm:
            with st.container(border=True):
                st.markdown(f"**Run Breakdown — {AGENT_META[h_agent]['label']}**")
                st.metric("Outcome", status_txt)
                st.metric("Steps Taken", f"{run['steps']} (Optimal L*={bundle['shortest_path_length']})")
                st.metric("Revisit Rate", f"{run['revisit_rate']:.3f}")
                st.metric("Wall Bumps", f"{run['wall_hits']}")
    else:
        st.info("Place trained `.zip` checkpoints in `runs/models/` to inspect live visitation heatmaps.")

    with st.expander("Explore & Download Raw CSV Data", icon=":material/download:"):
        st.download_button("Download summary.csv", summary_df.to_csv(index=False).encode("utf-8"), "summary.csv", "text/csv")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)