"""Request traces for the console: a list of recent requests, one request's timeline, and a summary.

  GET /traces             recent requests with outcome, duration and the user's rating
  GET /traces/summary     outcomes, time per stage, model speed and ratings over a period
  GET /traces/{trace_id}  one request: when each step ran, its model calls and (admins only) each layer's decision

Who sees what: a user their own requests, a tenant admin their tenant's, a super admin all. A trace the caller may not
see answers 404, exactly like one that does not exist.

Traces hold no question, answer or document text (app/rag/tracing.py). These endpoints also leave out the question's
hash (a short question could be guessed from it), chunk ids and Layer 1's detector scores.

The newest TRACE_TAIL_BYTES of the log are read on each call, topped up from the latest archive after a rotation. Older
requests stay in the files: use scripts/trace_report.py for them.
"""
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app import log_files
from app.auth import User, get_current_user
from app.monitoring import TRACE_TAIL_BYTES, _since, _tail_jsonl, percentile
from app.rag import tracing

router = APIRouter(prefix="/traces", tags=["Traces"])

MAX_HOURS = 24 * 90
_DECISIONS = {   # what an admin sees of each layer: its verdict and counts
    "layer1": ("action", "final_risk"),
    "layer2": ("status", "n_in", "tier_1", "tier_2", "withheld", "quarantined", "unauthorized"),
    "layer3": ("decision", "reason_code", "verified", "failed", "contradictions", "grounding_ratio", "safety_flagged"),
}


def _read(path: Optional[str]) -> List[Dict[str, Any]]:
    """The newest records of a log, oldest first."""
    if not path:
        return []
    size = os.path.getsize(path) if os.path.exists(path) else 0
    records = _tail_jsonl(path)
    older = log_files.archives(path)
    if size < TRACE_TAIL_BYTES and older:
        records = _tail_jsonl(older[-1], TRACE_TAIL_BYTES - size) + records
    return [r for r in records if isinstance(r, dict) and r.get("trace_id")]


def _may_see(user: User, trace: Dict[str, Any]) -> bool:
    attrs = trace.get("attributes") or {}
    if user.is_admin:
        return user.manages(attrs.get("tenant_id") or "")
    return (attrs.get("user_id"), attrs.get("tenant_id")) == (user.username, user.tenant_id)


def _visible(user: User, hours: Optional[float] = None) -> List[Dict[str, Any]]:
    traces = [t for t in _read(tracing.trace_log_path()) if _may_see(user, t)]
    if hours is None:
        return traces
    return _since(traces, "started_at", datetime.now(timezone.utc) - timedelta(hours=hours))


def _ratings() -> Dict[str, Dict[str, Any]]:
    """The last rating of each trace (a thumbs down followed by its reason is two records)."""
    return {r["trace_id"]: r for r in _read(tracing.feedback_log_path())}


def _row(trace: Dict[str, Any], rating: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    attrs = trace.get("attributes") or {}
    return {
        "trace_id": trace["trace_id"], "started_at": trace.get("started_at"), "user": attrs.get("user_id"),
        "tenant": attrs.get("tenant_id"), "outcome": trace.get("outcome") or "unknown", "total_ms": trace.get("total_ms"),
        "llm_calls": len(trace.get("llm_calls", [])), "output_tokens": trace.get("output_tokens"),
        "errors": len(trace.get("errors", [])),
        "rating": (rating or {}).get("rating"), "reason": (rating or {}).get("reason"),
    }


@router.get("")
def list_traces(
    hours: float = Query(24, gt=0, le=MAX_HOURS),
    outcome: Optional[str] = None,
    rating: Optional[str] = Query(None, pattern="^(up|down|none)$"),
    reason: Optional[str] = None,
    limit: int = Query(200, ge=1, le=1000),
    user: User = Depends(get_current_user),
):
    """Recent requests, newest first. `matched` counts every request that fits the filters, `traces` holds up to `limit`."""
    ratings = _ratings()
    rows = [_row(t, ratings.get(t["trace_id"])) for t in _visible(user, hours)]
    if outcome:
        rows = [r for r in rows if r["outcome"] == outcome]
    if rating:
        rows = [r for r in rows if (r["rating"] or "none") == rating]
    if reason:
        rows = [r for r in rows if r["reason"] == reason]
    rows.sort(key=lambda r: r["started_at"] or "", reverse=True)
    return {"enabled": tracing.trace_log_path() is not None, "matched": len(rows), "traces": rows[:limit]}


@router.get("/summary")
def summarise_traces(hours: float = Query(24, gt=0, le=MAX_HOURS), user: User = Depends(get_current_user)):
    """Outcomes, median and 95th-percentile time per stage, ratings, and the course over time (hourly buckets up to two
    days, daily beyond; UTC)."""
    traces, ratings = _visible(user, hours), _ratings()
    stages: Dict[str, List[float]] = defaultdict(list)
    buckets: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"total_ms": [], "tokens_per_s": []})
    rated = Counter()
    reasons = Counter()
    for t in traces:
        started = datetime.fromisoformat(t["started_at"]).astimezone(timezone.utc)
        bucket = buckets[started.strftime("%Y-%m-%dT%H:00:00+00:00" if hours <= 48 else "%Y-%m-%dT00:00:00+00:00")]
        bucket["total_ms"].append(t.get("total_ms"))
        bucket["tokens_per_s"] += [c["tokens_per_s"] for c in t.get("llm_calls", []) if c.get("tokens_per_s")]
        for s in t.get("spans", []):
            if s.get("name"):
                stages[s["name"]].append(s.get("duration_ms"))
        r = ratings.get(t["trace_id"])
        if r:
            rated[r.get("rating")] += 1
            if r.get("rating") == "down" and r.get("reason"):
                reasons[r["reason"]] += 1
    totals = [t.get("total_ms") for t in traces]
    return {
        "enabled": tracing.trace_log_path() is not None,
        "requests": len(traces),
        "total_ms": {"p50": percentile(totals, 50), "p95": percentile(totals, 95)},
        "outcomes": dict(Counter(t.get("outcome") or "unknown" for t in traces).most_common()),
        "stages": [{"stage": n, "requests": len(v), "p50": percentile(v, 50), "p95": percentile(v, 95)} for n, v in stages.items()],
        "over_time": [{"time": k, "requests": len(b["total_ms"]), "total_ms_p50": percentile(b["total_ms"], 50),
                       "tokens_per_s_p50": percentile(b["tokens_per_s"], 50)} for k, b in sorted(buckets.items())],
        "ratings": {"up": rated["up"], "down": rated["down"]}, "reasons": dict(reasons.most_common()),
    }


@router.get("/{trace_id}")
def get_trace(trace_id: str, user: User = Depends(get_current_user)):
    trace = next((t for t in _visible(user) if t["trace_id"] == trace_id), None)
    if trace is None:
        raise HTTPException(status_code=404, detail="Unknown trace.")
    out = {**_row(trace, _ratings().get(trace_id)), "timeline": tracing.timeline(trace)}
    if user.is_admin:
        spans = {s.get("name"): s.get("attrs") or {} for s in trace.get("spans", [])}
        out["decisions"] = {layer: {k: spans[layer][k] for k in keys if k in spans[layer]}
                            for layer, keys in _DECISIONS.items() if layer in spans}
        out["error_list"] = [{"stage": e.get("stage"), "type": e.get("type")} for e in trace.get("errors", [])]
    return out
