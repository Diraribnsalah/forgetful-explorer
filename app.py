"""The Forgetful Explorer — Public interactive Streamlit platform."""

from __future__ import annotations

import streamlit as st

from ui.engine import load_base_config, load_results_csvs, resolve_path
from ui.leaderboard import get_global_leaderboard, get_platform_stats
from ui.race_adapter import AGENT_META
from ui.tab_arena import render_arena_tab
from ui.tab_human import render_human_tab
from ui.tab_results import render_results_tab

st.set_page_config(
    page_title="The Forgetful Explorer",
    page_icon=":material/explore:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1240px; }
      div[data-testid="stMetric"] {
        background: #171f30;
        border: 1px solid #2b3650;
        border-radius: 10px;
        padding: 10px 14px;
      }
      .agent-card {
        background: #171f30;
        border: 1px solid #2b3650;
        border-radius: 12px;
        padding: 16px;
        height: 100%;
      }
      .agent-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 999px;
        margin-right: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_leaderboard_tab() -> None:
    st.subheader("Global Explorer Leaderboard")
    st.caption("Ranked by rating points, mazes solved, and blind navigation efficiency.")

    stats = get_platform_stats()
    m1, m2, m3 = st.columns(3)
    m1.metric("Saved Community Runs", f"{stats['total_runs']:,}")
    m2.metric("Mazes Solved", f"{stats['total_solved']:,}")
    m3.metric("Unique Players", f"{stats['unique_players']:,}")

    st.divider()
    lb = get_global_leaderboard(limit=25)
    if lb.empty:
        st.info("No scores saved yet. Solve a maze in the Play tab and submit your nickname.", icon=":material/info:")
    else:
        st.dataframe(lb, use_container_width=True, hide_index=True)


def _render_about_tab(cfg: dict) -> None:
    st.subheader("How Much Does Memory Help?")
    st.write(
        "Each explorer must locate the goal inside an unseen 11×11 maze within 300 steps while observing "
        "only a small local window around itself (3×3, 5×5, or 7×7). All three learned agents are trained "
        "with PPO under identical hyperparameters — only their memory architecture changes."
    )

    cols = st.columns(4)
    details = {
        "basic": "Sees only the current observation window. Without memory, identical corridors look indistinguishable.",
        "stack": "Stacks the 4 most recent observation windows, helping avoid immediate backtracking.",
        "lstm": "Maintains a recurrent hidden state across steps, forming an implicit internal map of visited corridors.",
        "wall": "Hand-coded right-hand rule baseline. Guaranteed to solve loop-free mazes without any training.",
    }
    for col, key in zip(cols, ("basic", "stack", "lstm", "wall")):
        meta = AGENT_META[key]
        col.markdown(
            f"""
            <div class="agent-card">
              <div style="font-weight:700;font-size:16px;color:{meta['color']};margin-bottom:8px;">
                <span class="agent-dot" style="background:{meta['color']};"></span>{meta['label']}
              </div>
              <div style="font-size:13.5px;color:#cbd5e1;line-height:1.5;">{details[key]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### Why Survivorship Bias Matters")
    st.write(
        "Comparing agents solely by average steps on *solved* mazes hides failures: a weak memoryless agent "
        "only solves short, easy mazes and times out on long ones, artificially lowering its 'steps to goal'. "
        "The Results tab contrasts solved-only steps against all-episode cost to reveal the full picture."
    )

    with st.expander("System Diagnostics", icon=":material/tune:"):
        summary_df, episodes_df = load_results_csvs()
        models_dir = resolve_path(cfg["paths"]["models_dir"])
        n_ckpts = len(list(models_dir.glob("*.zip"))) if models_dir.is_dir() else 0
        st.write(f"- Evaluation records loaded: `{0 if episodes_df is None else len(episodes_df):,}` episodes")
        st.write(f"- Model checkpoints detected: `{n_ckpts}` `.zip` files in `{models_dir}`")


def main() -> None:
    try:
        cfg = load_base_config()
    except FileNotFoundError as exc:
        st.error(f"Could not load project configuration: {exc}")
        return

    st.title("The Forgetful Explorer")
    st.caption("Interactive POMDP Navigation Platform — Watch, Play, and Measure How Memory Shapes Intelligence")

    tab_race, tab_play, tab_results, tab_lb, tab_about = st.tabs(
        [
            ":material/flag: Race",
            ":material/sports_esports: Play",
            ":material/monitoring: Results",
            ":material/leaderboard: Leaderboard",
            ":material/menu_book: About",
        ]
    )

    with tab_race:
        render_arena_tab(cfg)
    with tab_play:
        render_human_tab(cfg)
    with tab_results:
        render_results_tab(cfg)
    with tab_lb:
        _render_leaderboard_tab()
    with tab_about:
        _render_about_tab(cfg)


if __name__ == "__main__":
    main()