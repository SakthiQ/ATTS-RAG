"""Draws request traces in the console: one request's timeline, and the admin "Traces" section.

The functions that shape the data (timeline_rows, seconds) use no Streamlit, so they are tested on their own."""
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

PIPELINE, MODEL = "Pipeline step", "Language model"
# Two hues checked for colour-blind safety on the console's dark background; every bar also has a text label
COLORS = alt.Scale(domain=[PIPELINE, MODEL], range=["#338ced", "#e76624"])
MODEL_COLOR = "#e76624"
STAGES = {"layer1": "Layer 1 check", "retrieval": "Search", "rerank": "Rerank", "layer2": "Layer 2 check",
          "assembly": "Build context", "layer3": "Layer 3 (all)", "layer3.generate": "Draft answer",
          "layer3.safety": "Safety scan", "layer3.verify": "Verify claims", "layer3.chart": "Chart"}
OUTCOMES = {"answered": "Answered", "blocked_l1": "Blocked by Layer 1", "no_relevant": "Nothing relevant found",
            "blocked_l2": "Blocked by Layer 2", "rejected_l3": "Rejected by Layer 3", "error": "Error"}
DECISION_LABELS = {"n_in": "passages checked", "tier_1": "trusted (tier 1)", "tier_2": "usable (tier 2)", "reason_code": "reason",
                   "verified": "claims verified", "failed": "claims left out", "contradictions": "claims contradicted",
                   "grounding_ratio": "share verified"}
RATINGS = {"up": "👍", "down": "👎"}
MIN_MODEL_PART_MS = 50   # waiting or loading shorter than this is noise


def seconds(ms):
    if ms is None:
        return "–"
    if 0 <= ms < 1:
        return "<1 ms"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def timeline_rows(timeline):
    """One row per bar: {"step", "kind", "start", "end" (seconds), "label"}, in the order they started.

    A model call is split into waiting for its turn, loading, reading the prompt and writing. The step that contains
    it (drafting, the chart) is then left out, as is Layer 3 as a whole once its parts are shown."""
    spans, calls = timeline.get("spans") or [], timeline.get("llm_calls") or []
    has_parts = any((s.get("name") or "").startswith("layer3.") for s in spans)
    rows = []

    def add(step, kind, start_ms, ms):
        rows.append({"step": step, "kind": kind, "start": start_ms / 1000, "end": (start_ms + ms) / 1000, "label": seconds(ms)})

    for s in spans:
        name, start, ms = s.get("name"), s.get("start_ms") or 0, s.get("duration_ms") or 0
        contains_call = any(start - 1 <= c.get("at_ms", -1) <= start + ms for c in calls)
        if (name == "layer3" and has_parts) or (name in ("layer3.generate", "layer3.chart") and contains_call):
            continue
        add(STAGES.get(name, name), PIPELINE, start, ms)
    for c in calls:
        purpose = c.get("purpose") or "answer"
        suffix = "" if purpose == "answer" else f" ({purpose.replace('_', ' ')})"
        at, wait = c.get("at_ms") or 0, c.get("wait_ms") or 0
        if wait >= MIN_MODEL_PART_MS:
            add(f"Wait for model{suffix}", MODEL, at - wait, wait)
        if c.get("prompt_eval_ms") is None and c.get("eval_ms") is None:   # a failed call, or no timings from the model
            add(f"Model call{suffix}", MODEL, at, c.get("wall_ms") or 0)
            continue
        load = c.get("load_ms") or 0
        if load >= MIN_MODEL_PART_MS:
            add(f"Load model{suffix}", MODEL, at, load)
        read = c.get("prompt_eval_ms") or 0
        add(f"Read prompt{suffix}", MODEL, at + load, read)
        add(f"Write{suffix}", MODEL, at + load + read, c.get("eval_ms") or 0)
    return sorted(rows, key=lambda r: r["start"])


def render_timeline(timeline, key):
    rows = timeline_rows(timeline or {})
    if not rows:
        return
    df = pd.DataFrame(rows)
    steps = list(dict.fromkeys(df["step"]))
    longest = max(df["end"].max(), (timeline.get("total_ms") or 0) / 1000)
    df["bar_end"] = df["end"].clip(lower=df["start"] + longest * 0.004)   # a 2 ms step still gets a sliver
    base = alt.Chart(df).encode(y=alt.Y("step:N", sort=steps, title=None, axis=alt.Axis(labelLimit=200)))
    bars = base.mark_bar(height=12, cornerRadius=2).encode(
        x=alt.X("start:Q", title="Seconds since the question arrived", scale=alt.Scale(domain=[0, longest * 1.12], nice=False)),
        x2="bar_end:Q", color=alt.Color("kind:N", scale=COLORS, legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("step:N", title="Step"), alt.Tooltip("label:N", title="Took"),
                 alt.Tooltip("start:Q", title="Started at (s)", format=".2f")])
    labels = base.mark_text(align="left", dx=6, color="#c3c3cc").encode(x="bar_end:Q", text="label:N")
    st.altair_chart((bars + labels).properties(height=26 * len(steps) + 70, background="transparent"), width="stretch", key=key)

    facts = [f"{c.get('model', 'model')}: {c.get('prompt_tokens', '?')} tokens read, {c.get('output_tokens', '?')} written"
             + (f" at {c['tokens_per_s']:.1f} tokens/s" if c.get("tokens_per_s") else "")
             + (" (cut off at the length limit)" if c.get("done_reason") == "length" else "")
             + (" (failed)" if c.get("status") == "error" else "") for c in timeline.get("llm_calls") or []]
    versions = ", ".join(f"{k.replace('_sha', '')} `{v}`" for k, v in (timeline.get("versions") or {}).items())
    if facts:
        st.caption(" · ".join(facts))
    if versions:
        st.caption(f"Versions: {versions}")


# ---- admin section ------------------------------------------------------------------------------------------

def _stage_chart(stages):
    order = [s for s in STAGES if s != "layer3"]
    rows = [{"stage": STAGES[s["stage"]], "median": s["p50"] / 1000, "p95": s["p95"] / 1000,
             "label": f"{seconds(s['p50'])} / {seconds(s['p95'])}"}
            for s in sorted((s for s in stages if s["stage"] in order and s["p50"] is not None), key=lambda s: order.index(s["stage"]))]
    if not rows:
        return
    st.markdown("**Time per step**")
    st.caption("Bar: median. Line: 95th percentile, the time 19 of 20 requests stay under.")
    df = pd.DataFrame(rows)
    y = alt.Y("stage:N", sort=[r["stage"] for r in rows], title=None)
    x_max = df["p95"].max() * 1.35 or 1
    tip = [alt.Tooltip("stage:N", title="Step"), alt.Tooltip("label:N", title="Median / 95th percentile")]
    bars = alt.Chart(df).mark_bar(height=12, cornerRadiusEnd=4, color="#338ced").encode(
        x=alt.X("median:Q", title="Seconds", scale=alt.Scale(domain=[0, x_max], nice=False)), y=y, tooltip=tip)
    ticks = alt.Chart(df).mark_tick(color="#c3c3cc", thickness=2, size=16).encode(x="p95:Q", y=y, tooltip=tip)
    text = alt.Chart(df).mark_text(align="left", dx=8, color="#c3c3cc").encode(x="p95:Q", y=y, text="label:N")
    st.altair_chart((bars + ticks + text).properties(height=28 * len(rows) + 50, background="transparent"), width="stretch")


def _over_time_chart(points, field, title, unit, color, daily):
    """One line over time. Daily buckets are UTC days, so they are drawn on a UTC axis; hourly ones in local time."""
    def when(p):
        at = datetime.fromisoformat(p["time"])
        return at.strftime("%d %b") if daily else at.astimezone().strftime("%d %b, %H:%M")
    rows = [{"time": p["time"], "when": when(p), "value": p[field] / (1000 if field == "total_ms_p50" else 1), "requests": p["requests"]}
            for p in points if p.get(field) is not None]
    if not rows:
        return
    st.markdown(f"**{title}**")
    st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_line(color=color, strokeWidth=2, point=alt.OverlayMarkDef(size=60, color=color)).encode(
        x=alt.X("time:T", title=None, scale=alt.Scale(type="utc" if daily else "time"),
                axis=alt.Axis(format="%d %b" if daily else "%H:%M", tickCount=min(len(rows), 8) if not daily else "day", labelOverlap=True)), y=alt.Y("value:Q", title=unit, scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("when:N", title="Day (UTC)" if daily else "From"), alt.Tooltip("value:Q", title=unit, format=".1f"),
                 alt.Tooltip("requests:Q", title="Requests")]).properties(height=200, background="transparent"), width="stretch")


def _render_summary(summary, reason_labels, daily):
    n, ratings = summary["requests"], summary["ratings"]
    rated = ratings["up"] + ratings["down"]
    with st.container(horizontal=True):
        st.metric("Requests", n, border=True)
        st.metric("Median time", seconds(summary["total_ms"]["p50"]), border=True)
        st.metric("95th percentile", seconds(summary["total_ms"]["p95"]), border=True)
        st.metric("Answered", f"{100 * summary['outcomes'].get('answered', 0) / n:.0f}%", border=True)
        st.metric("Thumbs up", f"{ratings['up']} of {rated}" if rated else "No ratings", border=True)
    left, right = st.columns(2, gap="large")
    with left:
        _stage_chart(summary["stages"])
        st.markdown("**Outcomes**")
        st.dataframe([{"Outcome": OUTCOMES.get(k, k), "Requests": v, "Share": v / n} for k, v in summary["outcomes"].items()],
                     hide_index=True, column_config={"Share": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    with right:
        _over_time_chart(summary["over_time"], "total_ms_p50", "Median time per request", "Seconds", "#338ced", daily)
        _over_time_chart(summary["over_time"], "tokens_per_s_p50", "Model writing speed", "Tokens per second", MODEL_COLOR, daily)
        if summary["reasons"]:
            st.markdown("**Why answers were rated down**")
            st.dataframe([{"Reason": reason_labels.get(k, k), "Answers": v} for k, v in summary["reasons"].items()], hide_index=True)


def _render_detail(trace, reason_labels):
    st.markdown(f"#### Request `{trace['trace_id'][:12]}`")
    rating = RATINGS.get(trace["rating"], "")
    reason = reason_labels.get(trace["reason"], trace["reason"])
    st.caption(" · ".join(x for x in (OUTCOMES.get(trace["outcome"], trace["outcome"]), seconds(trace["total_ms"]),
                                      f"user {trace['user']}", rating + (f" {reason}" if reason else "")) if x))
    for e in trace.get("error_list") or []:
        st.error(f"{e['type']} in {STAGES.get(e['stage'], e['stage'])}")
    render_timeline(trace["timeline"], key=f"trace_{trace['trace_id']}")
    decisions = trace.get("decisions") or {}
    for col, (layer, values) in zip(st.columns(max(1, len(decisions))), decisions.items()):
        with col.container(border=True):
            st.markdown(f"**Layer {layer[-1]}**")
            st.markdown("\n".join(f"- {DECISION_LABELS.get(k, k.replace('_', ' '))}: **{v}**" for k, v in values.items() if v is not None))


def render_traces_page(api, error_text, reason_labels, show_tenant):
    """Admin section: filters, summary, table of requests, and the timeline of the selected one."""
    periods = {24: "24 hours", 24 * 7: "7 days", 24 * 30: "30 days", 24 * 90: "90 days"}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        hours = st.selectbox("Period", list(periods), index=1, format_func=lambda h: f"Last {periods[h]}", key="tr_hours", width=180)
        outcome = st.selectbox("Outcome", ["all", *OUTCOMES], format_func=lambda o: OUTCOMES.get(o, "All"), key="tr_outcome", width=220)
        rating = st.selectbox("Rating", ["all", "up", "down", "none"], key="tr_rating", width=160,
                              format_func={"all": "All", "up": "👍 Up", "down": "👎 Down", "none": "Not rated"}.get)
        reason = st.selectbox("Reason", ["all", *reason_labels], format_func=lambda r: reason_labels.get(r, "All"),
                              key="tr_reason", width=200) if rating == "down" else "all"

    r = api("GET", "/traces/summary", params={"hours": hours}, timeout=20)
    if r.status_code != 200:
        st.error(error_text(r))
        return
    summary = r.json()
    if not summary["enabled"]:
        st.info("Request traces are switched off (TRACE_LOG=off).")
        return
    if not summary["requests"]:
        st.info(f"No requests in the last {periods[hours]}.")
        return
    _render_summary(summary, reason_labels, daily=hours > 48)

    params = {k: v for k, v in (("hours", hours), ("outcome", outcome), ("rating", rating), ("reason", reason)) if v != "all"}
    r = api("GET", "/traces", params=params, timeout=20)
    if r.status_code != 200:
        st.error(error_text(r))
        return
    body = r.json()
    rows = body["traces"]
    st.markdown("#### Requests")
    if not rows:
        st.info("No requests match these filters.")
        return
    shown = f"the newest {len(rows)} of " if body["matched"] > len(rows) else ""
    st.caption(f"Showing {shown}{body['matched']}. Select a row to see its timeline. Questions and answers are never recorded.")
    table = pd.DataFrame([{
        "Time": datetime.fromisoformat(t["started_at"]).astimezone(), "User": t["user"],
        **({"Tenant": t["tenant"]} if show_tenant else {}), "Outcome": OUTCOMES.get(t["outcome"], t["outcome"]),
        "Seconds": (t["total_ms"] or 0) / 1000, "Tokens written": t["output_tokens"],
        "Rating": RATINGS.get(t["rating"], ""), "Reason": reason_labels.get(t["reason"], ""), "Trace": t["trace_id"][:12],
    } for t in rows])
    event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", key="tr_table",
                         column_config={"Time": st.column_config.DatetimeColumn(format="D MMM, HH:mm:ss"),
                                        "Seconds": st.column_config.NumberColumn(format="%.1f")})
    picked = [i for i in event.selection.rows if i < len(rows)]
    if picked:
        r = api("GET", f"/traces/{rows[picked[0]]['trace_id']}", timeout=20)
        if r.status_code == 200:
            _render_detail(r.json(), reason_labels)
        else:
            st.error(error_text(r))
