"""Interactive client for the local Elf Calculator API."""

import json
import os
from pathlib import Path
import re
from html import escape
import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from header import banner

HERE = Path(__file__).resolve().parent
API = os.environ.get("SANTA_API_URL", "http://127.0.0.1:8000").rstrip("/")
NAMES = {
    "fixed": "Fixed pair",
    "extra_trees": "Extra Trees",
    "pair_trees": "Pairwise Extra Trees",
    "lgb_cost": "LightGBM · cost",
    "xgb_cost": "XGBoost · cost",
    "lgb_classifier": "LightGBM · classifier",
    "xgb_classifier": "XGBoost · classifier",
}
st.set_page_config(page_title="Elf Calculator · Santa 2026", page_icon="🌲", layout="wide")
st.html(HERE / "style.css")
st.html(banner())


def get(path):
    r = httpx.get(API + path, timeout=6, trust_env=False)
    r.raise_for_status()
    return r.json()


def post(path, payload):
    r = httpx.post(API + path, json=payload, timeout=20, trust_env=False)
    if r.status_code == 422:
        details = r.json().get("detail")
        if isinstance(details, list):
            details = details[0]["msg"]
        raise ValueError(str(details))
    r.raise_for_status()
    return r.json()


def heading(title, caption):
    st.html(
        f'<div class="panel-title">{escape(title)}</div><div class="explain">{escape(caption)}</div>'
    )


def stats(items):
    st.html(
        '<div class="scoreline">'
        + "".join(
            f'<div class="stat"><div class="stat-label">{title}</div><div class="stat-value">{value}</div><div class="stat-help">{help_text}</div></div>'
            for title, value, help_text in items
        )
        + "</div>"
    )


def overview(s):
    totals = s["scored_totals"]
    saved = totals["previous"] - totals["final"]
    pct = 100 * (1 - totals["final"] / totals["official_sample"])
    stats(
        [
            ("Total instructions", f"{totals['final']:,}", "Lower scores are better"),
            ("Puzzles verified", f"{s['verified_rows']:,}", "<b>100% passed replay</b>"),
            ("Saved vs. sample", f"{pct:.2f}%", f"From {totals['official_sample']:,} steps"),
            ("Latest improvement", f"{saved:,}", f"Across {s['improved_rows']:,} puzzles"),
        ]
    )
    a, b = st.columns([1.03, 1], gap="medium")
    with a, st.container(key="panel_progress"):
        heading("Search progress", "Total instructions across all scored puzzles")
        stages = [
            ("Fixed pair", "fixed"),
            ("Learned pair", "learned"),
            ("Wider search", "refined"),
            ("Single search run", "restart"),
            ("Combined programs", "final"),
        ]
        marks = ""
        for name, key in stages:
            val = totals[key]
            color = "#19695b" if key == "final" else "#92b8aa"
            marks += f"""<div class="entry"><div class="metric-row"><span>{name}</span><b>{val:,}</b></div><div class="track"><div class="fill" style="width:{100*val/max(totals[k] for _,k in stages):.2f}%;background:{color}"></div></div></div>"""
        st.html("<div>" + marks + "</div>")
        net = totals["fixed"] - totals["learned"]
        st.html(
            f'<div class="highlight">With two policies per non-tiny puzzle, the model saved <strong>{net:,} steps</strong> against the fixed pair.</div>'
        )
    with b, st.container(key="panel_histogram"):
        heading("Program lengths", "Number of puzzles in each 25-instruction range")
        rows = s["histogram"]
        fig = go.Figure(
            go.Bar(
                x=[r["start"] + 12.5 for r in rows],
                y=[r["count"] for r in rows],
                customdata=[[r["start"], r["end"]] for r in rows],
                hovertemplate="%{customdata[0]}–%{customdata[1]} instructions<br><b>%{y} puzzles</b><extra></extra>",
                width=21,
                marker_color=[
                    "#e88850" if r["start"] <= s["median"] <= r["end"] else "#2c796b" for r in rows
                ],
            )
        )
        fig.update_layout(
            height=255,
            margin=dict(t=9, b=32, l=34, r=8),
            font=dict(family="Arial", color="#536c65", size=12),
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis=dict(range=[0, max(380,s["longest"]+25)], dtick=50, showgrid=False, fixedrange=True),
            yaxis=dict(gridcolor="#e8eee9", zeroline=False, fixedrange=True),
            hoverlabel=dict(bgcolor="white"),
        )
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key="distribution")
        st.html(
            f'<div class="highlight">Median <strong>{s["median"]:g}</strong> steps &nbsp; · &nbsp; Longest <strong>{s["longest"]}</strong> &nbsp; · &nbsp; Limit <strong>4,096</strong></div>'
        )
    st.html(
        f'<div class="strip"><span class="tag"><span class="dot"></span>Verified locally</span>Independent replay of the exported CSV<span class="checksum">SHA-256 &nbsp; {s["sha256"][:16]}…</span></div>'
    )
    with st.expander("See the complete score breakdown"):
        st.caption(
            "The two pairs use the same call budget. Later stages can use more computation. The previous release and the restart are independent candidates."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Stage": [k.replace("_", " ").title() for k in totals],
                    "Instructions": list(totals.values()),
                }
            ),
            hide_index=True,
        )
        st.code(s["sha256"], language=None)


def numbers(raw):
    if not raw.strip() or not re.fullmatch(r"[0-9,\s]+", raw):
        raise ValueError("Use positive integers separated by commas or spaces.")
    return [int(x) for x in re.split(r"[,\s]+", raw.strip()) if x]


def lab(health):
    a, b = st.columns([0.88, 1.25], gap="medium")
    with a, st.container(key="panel_input"):
        heading("Build a program", "Enter up to 8 starting values and 32 targets.")
        preset = st.selectbox(
            "Example",
            ["Power ladder", "Tiny puzzle", "Shared products"],
            label_visibility="collapsed",
        )
        presets = {
            "Power ladder": ("2, 3, 5, 7", "16, 31, 125, 625, 2026", "10000"),
            "Tiny puzzle": ("3", "1, 2, 5, 8", "9"),
            "Shared products": ("4, 9, 11", "81, 121, 396, 1089, 4356, 17424", "20000"),
        }
        first, second, cap = presets[preset]
        with st.form("request" + preset):
            atext = st.text_input("Starting values", first)
            btext = st.text_input("Targets", second)
            ceiling = st.text_input("Maximum allowed value", cap)
            submitted = st.form_submit_button("Solve puzzle", type="primary", width="stretch")
        st.caption(
            "A target stays covered after its register is overwritten. Every intermediate value must be positive and within the limit."
        )
        if (
            submitted
            or "result" not in st.session_state
            or st.session_state.get("example") != preset
        ):
            st.session_state.example = preset
            st.session_state.result = None
            try:
                request = dict(
                    starting_values=numbers(atext), targets=numbers(btext), value_limit=int(ceiling)
                )
                response = post("/v1/solve", request)
                check = post("/v1/verify", {**request, "program": response["program"]})
                if check["instructions"] != response["instructions"]:
                    raise ValueError("Replay mismatch")
                st.session_state.result = response
            except (ValueError, httpx.HTTPError) as e:
                st.error(str(e))
    with b, st.container(key="panel_trace"):
        r = st.session_state.get("result")
        if not r:
            st.info("Enter a valid puzzle to see the arithmetic trace.")
            return
        method = {
            "exact": "Exact breadth-first search",
            "covered": "Already covered",
            "binary": "Binary fallback",
        }.get(r["method"], r["method"])
        heading(
            "Execution trace", f'{r["instructions"]} steps  ·  {r["targets"]} targets  ·  {method}'
        )
        if r["initial_hits"]:
            st.caption("Already present — " + ", ".join(map(str, r["initial_hits"])))
        operators = {"*": "×", "/": "÷", "-": "−", "+": "+"}
        lines = ""
        for row in r["trace"]:
            flag = '<span class="new">Target</span>' if row["hit"] else "<span></span>"
            lines += f"""<div class="equation"><span class="number">{row['step']:02d}</span><span>{row['left']} {operators[row['op']]} {row['right']} = <b>{row['result']}</b></span><span class="slot">R{row['destination']}</span>{flag}</div>"""
        if lines:
            st.html('<div class="exec-list">' + lines + "</div>")
        st.html(
            f'<div class="strip"><span class="tag"><span class="dot"></span>Replay passed</span>Binary fallback uses {r["baseline"]} steps</div>'
        )
        st.download_button(
            "Download program",
            json.dumps(r["program"], separators=(",", ":")),
            "program.json",
            "application/json",
        )
        if r["policies"]:
            st.caption(
                f"{NAMES[health['selector']]} selected {' and '.join(r['policies'])}. Interactive solves use a smaller budget than the full batch."
            )


def models(s):
    study = s["study"]
    rows = pd.DataFrame(study["results"])
    winner = rows.loc[rows.chosen].iloc[0]
    ref = rows.loc[rows.family == "fixed"].iloc[0]
    stats(
        [
            (
                "Practice puzzles",
                str(study["development"] + study["holdout"]),
                "12 policy attempts each",
            ),
            (
                "Tuning trials",
                str(study["trials_per_family"] * (len(rows) - 1)),
                "Six model variants",
            ),
            ("Development saving", f"{ref.cv_steps-winner.cv_steps:,}", "Five validation folds"),
            (
                "Holdout saving",
                f"{ref.holdout_steps-winner.holdout_steps:,}",
                f"{study['holdout']} reserved puzzles",
            ),
        ]
    )
    with st.container(key="panel_models"):
        heading(
            "Model comparison",
            "Each method gets two search policies. Lower instruction counts are better.",
        )
        choice = st.radio(
            "Evaluation set",
            ["Development folds", "Reserved puzzles"],
            horizontal=True,
            label_visibility="collapsed",
        )
        col = "cv_steps" if choice == "Development folds" else "holdout_steps"
        rows["name"] = rows.family.map(NAMES)
        rows = rows.sort_values(col, ascending=False)
        gains = ref[col] - rows[col]
        fig = go.Figure(
            go.Bar(
                x=gains,
                y=rows.name,
                orientation="h",
                marker_color=["#e88850" if v else "#297769" for v in rows.chosen],
                text=gains,
                textposition="outside",
                cliponaxis=False,
                customdata=rows[col],
                hovertemplate="%{y}<br>%{customdata:,} instructions<extra></extra>",
            )
        )
        fig.update_layout(
            height=295,
            margin=dict(l=5, t=8, r=40, b=34),
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(family="Arial", color="#395b50", size=13),
            xaxis=dict(
                title="Instructions saved against the fixed pair",
                gridcolor="#e8eee9",
                fixedrange=True,
            ),
            yaxis=dict(automargin=True, fixedrange=True),
        )
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key="gains")
        st.html(
            f'<div class="highlight"><strong>{NAMES[winner.family]}</strong> was selected on development cost before checking the reserved puzzles. The practice set also informed solver design.</div>'
        )
    with st.expander("Inspect scores and tuned parameters"):
        st.dataframe(
            rows[["name", "cv_steps", "holdout_steps", "cv_seconds"]].rename(
                columns={
                    "name": "Model",
                    "cv_steps": "Development",
                    "holdout_steps": "Holdout",
                    "cv_seconds": "CV seconds",
                }
            ),
            hide_index=True,
        )
        st.json({NAMES[r["family"]]: r["params"] for r in study["results"] if r["params"]})


try:
    health = get("/health")
    evidence = get("/v1/summary") if health["evidence"] else None
except httpx.HTTPError:
    st.error("The calculator API is unavailable. Start the API service, then reconnect.")
    if st.button("Reconnect"):
        st.rerun()
    st.stop()

if evidence:
    overview_tab, lab_tab, models_tab = st.tabs(
        ["Overview", "Puzzle lab", "Model trials"], on_change="rerun", key="navigation"
    )
    if overview_tab.open:
        with overview_tab:
            overview(evidence)
    if lab_tab.open:
        with lab_tab:
            lab(health)
    if models_tab.open:
        with models_tab:
            models(evidence)
else:
    st.info("No experiment report is attached. The puzzle lab is using the fixed pair.")
    lab(health)
st.html(
    '<div class="footer">Santa 2026 &nbsp; / &nbsp; Local experiment &nbsp; · &nbsp; <a target="_blank" href="https://www.kaggle.com/competitions/santa-2026/overview/evaluation">Scoring rules ↗</a></div>'
)
