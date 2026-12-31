"""Race Arena: 4-agent animated Canvas race with interactive LSTM memory wipe."""

from __future__ import annotations

import copy
import json
import random
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.agents import AGENT_NAMES
from ui.engine import get_checkpoint_path, get_test_seeds, load_results_csvs
from ui.race_adapter import AGENT_META, run_race_bundle, run_wiped_lstm

ACTION_LABELS = ["Up", "Down", "Left", "Right"]


def _build_canvas_race_html(payload: dict[str, Any]) -> str:
    """Return a self-contained dark HTML5 Canvas race player with SVG controls & wipe marker."""
    safe_json = json.dumps(payload).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 4px 2px 8px 2px;
    background: transparent;
    color: #e8ecf5;
    font: 14px/1.45 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
  }}
  @media (max-width: 900px) {{
    .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .card {{
    background: #171f30;
    border: 1px solid #2b3650;
    border-radius: 12px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .card.wiped-card {{ border-color: #f43f5e; }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .title {{
    font-weight: 700;
    font-size: 15px;
    display: flex;
    align-items: center;
    gap: 7px;
  }}
  .swatch {{
    width: 10px;
    height: 10px;
    border-radius: 999px;
    display: inline-block;
  }}
  .pill {{
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid #33415c;
    color: #94a3b8;
    background: #0f1420;
    white-space: nowrap;
  }}
  .pill.solved {{ color: #34d399; border-color: #10b981; background: rgba(16,185,129,0.12); }}
  .pill.timeout {{ color: #f87171; border-color: #ef4444; background: rgba(239,68,68,0.12); }}
  .pill.wiped {{ color: #fda4af; border-color: #f43f5e; background: rgba(244,63,94,0.16); }}
  canvas {{
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 8px;
    background: #0b101b;
    display: block;
  }}
  .meta {{
    font-size: 12px;
    color: #9fb0cc;
    display: flex;
    justify-content: space-between;
  }}
  .controls {{
    margin-top: 14px;
    background: #171f30;
    border: 1px solid #2b3650;
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }}
  button {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 36px;
    padding: 0 12px;
    border-radius: 8px;
    border: 1px solid #3b4969;
    background: #1e2940;
    color: #e8ecf5;
    font: 600 13px system-ui, sans-serif;
    cursor: pointer;
    transition: background .15s, border-color .15s;
  }}
  button:hover {{ background: #273554; border-color: #4fd1c5; }}
  button.primary {{ background: #4fd1c5; color: #0b101b; border-color: #4fd1c5; }}
  button.primary:hover {{ background: #38bfb2; }}
  button.warn {{ border-color: #f43f5e; color: #fda4af; background: rgba(244,63,94,0.12); }}
  button.warn:hover {{ background: rgba(244,63,94,0.22); border-color: #fb7185; }}
  button svg {{ width: 15px; height: 15px; fill: currentColor; }}
  .scrubber {{
    flex: 1 1 190px;
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 170px;
  }}
  input[type="range"] {{ accent-color: #4fd1c5; cursor: pointer; }}
  .scrubber input[type="range"] {{ width: 100%; }}
  label.opt {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    color: #cbd5e1;
    cursor: pointer;
    user-select: none;
  }}
  .step-label {{
    font-variant-numeric: tabular-nums;
    font-size: 13px;
    color: #cbd5e1;
    min-width: 78px;
    text-align: right;
  }}
  [hidden] {{ display: none !important; }}
</style>
</head>
<body>
  <div id="grid" class="grid"></div>
  <div class="controls">
    <button id="playBtn" class="primary">
      <svg id="playIcon" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>
      <span id="playText">Play</span>
    </button>
    <button id="backBtn" title="Step back">
      <svg viewBox="0 0 24 24"><path d="M15.41 7.41 14 6l-6 6 6 6 1.41-1.41L10.83 12z"/></svg>
      Back
    </button>
    <button id="nextBtn" title="Step forward">
      Next
      <svg viewBox="0 0 24 24"><path d="M10 6 8.59 7.41 13.17 12l-4.58 4.59L10 18l6-6z"/></svg>
    </button>
    <button id="restartBtn" title="Restart">
      <svg viewBox="0 0 24 24"><path d="M12 5V1L7 6l5 5V7c3.31 0 6 2.69 6 6s-2.69 6-6 6-6-2.69-6-6H4c0 4.42 3.58 8 8 8s8-3.58 8-8-3.58-8-8-8z"/></svg>
      Restart
    </button>
    <button id="jumpWipeBtn" class="warn" hidden>
      <svg viewBox="0 0 24 24"><path d="M13 3c-4.97 0-9 4.03-9 9H1l3.89 3.89.07.14L9 12H6c0-3.87 3.13-7 7-7s7 3.13 7 7-3.13 7-7 7c-1.93 0-3.68-.79-4.94-2.06l-1.42 1.42A8.954 8.954 0 0 0 13 21c4.97 0 9-4.03 9-9s-4.03-9-9-9zm-1 5v5l4.28 2.54.72-1.21-3.5-2.08V8H12z"/></svg>
      <span id="jumpWipeText">Jump to wipe</span>
    </button>
    <div class="scrubber">
      <input id="scrub" type="range" min="0" max="1" value="0" />
      <span id="stepText" class="step-label">0 / 0</span>
    </div>
    <label class="opt">Speed
      <input id="speed" type="range" min="1" max="30" value="8" style="width:80px" />
    </label>
    <label class="opt"><input id="reveal" type="checkbox" /> Reveal maze</label>
    <label class="opt"><input id="heat" type="checkbox" /> Heatmap</label>
  </div>

<script>
const DATA = {safe_json};
const ORDER = [
  ['basic', 'Basic', '#f0a04b'],
  ['stack', 'Stack', '#b39dff'],
  ['lstm', 'LSTM', '#4fd1c5'],
  ['wall', 'Wall follower', '#94a3b8']
].filter(([k]) => DATA.runs[k]);

const gridEl = document.getElementById('grid');
for (const [k, name, color] of ORDER) {{
  gridEl.insertAdjacentHTML('beforeend', `
    <div id="card_${{k}}" class="card">
      <div class="card-head">
        <div class="title"><span class="swatch" style="background:${{color}}"></span>${{name}}</div>
        <span id="pill_${{k}}" class="pill">Ready</span>
      </div>
      <canvas id="c_${{k}}" width="330" height="330"></canvas>
      <div class="meta">
        <span id="st_${{k}}">Step 0</span>
        <span id="bp_${{k}}">0 bumps</span>
      </div>
    </div>
  `);
}}

const lastStep = Math.max(...ORDER.map(([k]) => DATA.runs[k].path.length - 1));
const scrub = document.getElementById('scrub');
scrub.max = String(lastStep);

const wipeAt = Number(DATA.wipe_at || -1);
const jumpBtn = document.getElementById('jumpWipeBtn');
if (wipeAt > 0) {{
  jumpBtn.hidden = false;
  document.getElementById('jumpWipeText').textContent = `Jump to wipe (${{wipeAt}})`;
}}

let t = wipeAt > 0 ? Math.max(0, Math.min(lastStep, wipeAt - 1)) : 0;
let timer = null;

function setPlayUI(playing) {{
  document.getElementById('playText').textContent = playing ? 'Pause' : 'Play';
  document.getElementById('playIcon').innerHTML = playing
    ? '<path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>'
    : '<path d="M8 5v14l11-7z"/>';
}}

function draw() {{
  const rad = (DATA.view - 1) / 2;
  const revealAll = document.getElementById('reveal').checked;
  const showHeat = document.getElementById('heat').checked;
  const n = DATA.grid.length;
  const s = 330 / n;

  scrub.value = String(t);
  document.getElementById('stepText').textContent = `${{t}} / ${{lastStep}}`;

  for (const [k, , color] of ORDER) {{
    const run = DATA.runs[k];
    const i = Math.min(t, run.path.length - 1);
    const [ar, ac] = run.path[i];
    const ctx = document.getElementById('c_' + k).getContext('2d');
    const near = (p, r, c) => Math.abs(p[0] - r) <= rad && Math.abs(p[1] - c) <= rad;

    const visits = Array.from({{ length: n }}, () => new Int16Array(n));
    let maxV = 1;
    for (let j = 0; j <= i; j++) {{
      const [pr, pc] = run.path[j];
      visits[pr][pc]++;
      if (visits[pr][pc] > maxV) maxV = visits[pr][pc];
    }}

    for (let r = 0; r < n; r++) {{
      for (let c = 0; c < n; c++) {{
        const wall = DATA.grid[r][c] === 1;
        const inView = near([ar, ac], r, c);
        let seen = revealAll || inView;
        if (!seen) {{
          for (let j = 0; j < i; j++) {{
            if (near(run.path[j], r, c)) {{ seen = true; break; }}
          }}
        }}
        if (wall) {{
          ctx.fillStyle = inView ? '#64748b' : (seen ? '#313d59' : '#121826');
        }} else if (showHeat && visits[r][c] > 0 && seen) {{
          const ratio = Math.min(1, visits[r][c] / Math.max(2, maxV));
          const g = Math.round(220 - 155 * ratio);
          ctx.fillStyle = `rgb(255, ${{g}}, 70)`;
        }} else {{
          ctx.fillStyle = inView ? '#e8ecf5' : (seen ? '#222c42' : '#0b101b');
        }}
        ctx.fillRect(c * s, r * s, s + 0.6, s + 0.6);
      }}
    }}

    // Vision window frame
    const isLstmWipedNow = (k === 'lstm' && wipeAt > 0 && i >= wipeAt);
    ctx.strokeStyle = isLstmWipedNow ? '#f43f5e' : color;
    ctx.lineWidth = isLstmWipedNow ? 2.2 : 1.6;
    const x0 = Math.max(0, ac - rad) * s;
    const y0 = Math.max(0, ar - rad) * s;
    const x1 = Math.min(n, ac + rad + 1) * s;
    const y1 = Math.min(n, ar + rad + 1) * s;
    ctx.strokeRect(x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2);

    // Optimal BFS trail when revealed
    if (revealAll && DATA.shortest_path && DATA.shortest_path.length > 1) {{
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.55)';
      ctx.lineWidth = 2.2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      DATA.shortest_path.forEach(([pr, pc], idx) => {{
        const px = (pc + 0.5) * s, py = (pr + 0.5) * s;
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }});
      ctx.stroke();
      ctx.setLineDash([]);
    }}

    // Crimson ring at the exact wipe location on the LSTM canvas
    if (k === 'lstm' && wipeAt > 0 && i >= wipeAt && wipeAt < run.path.length) {{
      const [wr, wc] = run.path[wipeAt];
      const wx = (wc + 0.5) * s, wy = (wr + 0.5) * s;
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(wx, wy, s * 0.44, 0, Math.PI * 2);
      ctx.stroke();
    }}

    const dot = ([r, c], fill, radFrac) => {{
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc((c + 0.5) * s, (r + 0.5) * s, s * radFrac, 0, Math.PI * 2);
      ctx.fill();
    }};

    dot(DATA.goal, '#ffd75e', 0.25);
    dot([ar, ac], color, 0.34);

    document.getElementById('st_' + k).textContent = `Step ${{i}}`;
    document.getElementById('bp_' + k).textContent = `${{run.bumps[i]}} bumps`;

    const card = document.getElementById('card_' + k);
    card.classList.toggle('wiped-card', isLstmWipedNow);

    const pill = document.getElementById('pill_' + k);
    if (run.solved && i === run.path.length - 1) {{
      pill.textContent = isLstmWipedNow ? 'Solved (wiped)' : 'Solved';
      pill.className = 'pill solved';
    }} else if (!run.solved && i === run.path.length - 1) {{
      pill.textContent = isLstmWipedNow ? 'Timeout (wiped)' : 'Timeout';
      pill.className = 'pill timeout';
    }} else if (isLstmWipedNow) {{
      pill.textContent = `Wiped @${{wipeAt}}`;
      pill.className = 'pill wiped';
    }} else {{
      pill.textContent = 'Running';
      pill.className = 'pill';
    }}
  }}
}}

function stop() {{
  if (timer) {{ clearInterval(timer); timer = null; }}
  setPlayUI(false);
}}
function go(step) {{
  t = Math.max(0, Math.min(lastStep, step));
  draw();
}}
function play() {{
  if (t >= lastStep) t = 0;
  stop();
  const fps = Math.max(1, Number(document.getElementById('speed').value) || 8);
  timer = setInterval(() => {{
    if (t >= lastStep) {{ stop(); return; }}
    go(t + 1);
  }}, 1000 / fps);
  setPlayUI(true);
}}

document.getElementById('playBtn').onclick = () => timer ? stop() : play();
document.getElementById('backBtn').onclick = () => {{ stop(); go(t - 1); }};
document.getElementById('nextBtn').onclick = () => {{ stop(); go(t + 1); }};
document.getElementById('restartBtn').onclick = () => {{ stop(); go(0); }};
jumpBtn.onclick = () => {{ stop(); go(Math.max(0, wipeAt - 1)); }};
scrub.oninput = (e) => {{ stop(); go(Number(e.target.value)); }};
document.getElementById('speed').onchange = () => {{ if (timer) play(); }};
document.getElementById('reveal').onchange = draw;
document.getElementById('heat').onchange = draw;

draw();
</script>
</body>
</html>"""


def _make_action_prob_fig(probs: list[float], agent: str, step_idx: int) -> go.Figure:
    meta = AGENT_META[agent]
    fig = go.Figure(
        go.Bar(
            x=ACTION_LABELS,
            y=probs,
            marker_color=meta["color"],
            text=[f"{p:.2f}" for p in probs],
            textposition="outside",
            textfont=dict(color="#e8ecf5", size=11),
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=10, r=10, t=28, b=12),
        title=dict(text=f"{meta['label']} — Step {step_idx}", x=0.5, font=dict(size=12, color="#e8ecf5")),
        yaxis=dict(range=[0, 1.2], tickformat=".1f", gridcolor="rgba(148,163,184,0.16)", color="#9fb0cc"),
        xaxis=dict(color="#cbd5e1"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(23,31,48,0.65)",
    )
    return fig


def _pick_random_maze(test_seeds: list[int]) -> None:
    current = st.session_state.get("arena_maze_seed")
    choices = [s for s in test_seeds if s != current] or test_seeds
    st.session_state["arena_maze_seed"] = random.choice(choices)


def render_arena_tab(cfg: dict[str, Any]) -> None:
    """Render the animated 4-agent Race tab with live LSTM memory wipe."""
    st.subheader("Live Agent Race")
    st.caption(
        "Watch Basic, Stack, LSTM, and a deterministic Wall Follower race through the same unseen maze — "
        "or erase the LSTM's hidden state mid-episode to see what happens when it forgets."
    )

    test_seeds = get_test_seeds(cfg)
    default_maze = 20084 if 20084 in test_seeds else test_seeds[0]
    allowed_views = cfg.get("observation", {}).get("allowed_views", [3, 5, 7])
    _, episodes_df = load_results_csvs()
    seed_options = (
        sorted(int(s) for s in episodes_df["seed"].dropna().unique())
        if (episodes_df is not None and "seed" in episodes_df.columns)
        else [0, 1, 2]
    )

    if "arena_maze_seed" not in st.session_state:
        st.session_state["arena_maze_seed"] = default_maze

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.25, 0.85, 0.8, 0.95, 0.95])
        chosen_maze = int(
            c1.selectbox("Test Maze", options=test_seeds, key="arena_maze_seed", format_func=lambda s: f"Maze #{s}")
        )
        chosen_view = int(
            c2.selectbox("Vision", options=allowed_views, index=0, format_func=lambda v: f"{v}×{v}", key="arena_view_size")
        )
        chosen_seed = int(
            c3.selectbox("Seed", options=seed_options, index=len(seed_options) - 1, key="arena_model_seed")
        )
        which_ckpt = c4.selectbox(
            "Checkpoint",
            options=["best", "final"],
            format_func=lambda w: "Best" if w == "best" else "Final",
            key="arena_ckpt_which",
        )
        c5.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        c5.button(
            "Random Maze",
            icon=":material/shuffle:",
            on_click=_pick_random_maze,
            args=(test_seeds,),
            use_container_width=True,
        )

    missing = [
        get_checkpoint_path(cfg, agent, chosen_view, chosen_seed, which=which_ckpt).name
        for agent in AGENT_NAMES
        if not get_checkpoint_path(cfg, agent, chosen_view, chosen_seed, which=which_ckpt).is_file()
    ]
    if missing:
        st.warning("Missing checkpoints: " + ", ".join(f"`{m}`" for m in missing))
        return

    with st.spinner("Running agents on the selected maze..."):
        base_payload = run_race_bundle(cfg, chosen_view, chosen_seed, chosen_maze, which_checkpoint=which_ckpt)

    # --- Interactive LSTM Memory Wipe Lab ---
    payload = copy.deepcopy(base_payload)
    base_lstm = base_payload["runs"]["lstm"]
    can_wipe = base_lstm["steps"] > 2

    with st.container(border=True):
        w1, w2 = st.columns([1.15, 1.85])
        wipe_enabled = w1.toggle(
            "Wipe LSTM memory mid-race",
            value=False,
            disabled=not can_wipe,
            key="arena_wipe_enabled",
            help="Zeroes out the LSTM's hidden and cell states at the selected step to test causal memory dependence.",
        )
        if wipe_enabled and can_wipe:
            max_wipe = base_lstm["steps"] - 1
            if "arena_wipe_step" not in st.session_state:
                st.session_state["arena_wipe_step"] = max(1, base_lstm["steps"] // 2)
            else:
                st.session_state["arena_wipe_step"] = max(1, min(int(st.session_state["arena_wipe_step"]), max_wipe))

            wipe_step = int(
                w2.slider(
                    "Erase LSTM hidden state at step",
                    min_value=1,
                    max_value=max_wipe,
                    key="arena_wipe_step",
                )
            )
            wiped_lstm = run_wiped_lstm(
                cfg, chosen_view, chosen_seed, chosen_maze, wipe_step, which_checkpoint=which_ckpt
            )
            payload["runs"]["lstm"] = wiped_lstm
            payload["wipe_at"] = wipe_step

            b_status = f"Solved in {base_lstm['steps']} steps" if base_lstm["solved"] else f"Timeout ({base_lstm['steps']})"
            w_status = f"Solved in {wiped_lstm['steps']} steps" if wiped_lstm["solved"] else f"Timeout ({wiped_lstm['steps']})"
            step_delta = wiped_lstm["steps"] - base_lstm["steps"]
            rev_delta = wiped_lstm["revisit_rate"] - base_lstm["revisit_rate"]
            st.caption(
                f"Causal impact at step **{wipe_step}**: Normal LSTM ({b_status}, revisit `{base_lstm['revisit_rate']:.3f}`) "
                f"→ Wiped LSTM ({w_status}, revisit `{wiped_lstm['revisit_rate']:.3f}` · "
                f"Δ steps `{step_delta:+d}`, Δ revisit `{rev_delta:+.3f}`)."
            )
        else:
            w2.caption("Toggle on to erase the LSTM's hidden state at any step and compare its path before vs after forgetting.")

    components.html(_build_canvas_race_html(payload), height=505, scrolling=False)

    # Summary table
    l_star = payload["shortest_path_length"]
    rows: list[dict[str, Any]] = []
    for key in ("basic", "stack", "lstm", "wall"):
        run = payload["runs"].get(key)
        if not run:
            continue
        eff = (l_star / run["steps"]) if (run["solved"] and run["steps"] > 0) else 0.0
        label = AGENT_META[key]["label"]
        if key == "lstm" and payload["wipe_at"] > 0:
            label = f"LSTM (wiped @{payload['wipe_at']})"
        rows.append(
            {
                "Explorer": label,
                "Memory": AGENT_META[key]["desc"],
                "Outcome": "Solved" if run["solved"] else "Timeout",
                "Steps": run["steps"],
                "Optimal L*": l_star,
                "Efficiency": f"{eff:.2f}" if eff > 0 else "0.00",
                "Revisit Rate": f"{run['revisit_rate']:.3f}",
                "Wall Bumps": run["wall_hits"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Action Probabilities Inspector
    prob_agents = [k for k in ("basic", "stack", "lstm") if payload["runs"].get(k, {}).get("action_probs")]
    if prob_agents:
        with st.expander("Inspect Action Probabilities by Step", icon=":material/tune:"):
            max_step = max(len(payload["runs"][k]["action_probs"]) for k in prob_agents) - 1
            slider_max = max(1, max_step)
            default_step = min(max(0, payload["wipe_at"]), slider_max)
            if "arena_prob_step" not in st.session_state:
                st.session_state["arena_prob_step"] = default_step
            else:
                st.session_state["arena_prob_step"] = max(
                    0, min(int(st.session_state["arena_prob_step"]), slider_max)
                )

            step_idx = st.slider("Step", 0, slider_max, key="arena_prob_step")
            cols = st.columns(len(prob_agents))
            for col, k in zip(cols, prob_agents):
                seq = payload["runs"][k]["action_probs"]
                safe_i = min(step_idx, len(seq) - 1)
                col.plotly_chart(
                    _make_action_prob_fig(seq[safe_i], k, safe_i),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"prob_chart_{k}",
                )