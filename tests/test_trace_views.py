"""Request traces in the console: the /traces endpoints (who sees what, filters, summary), the timeline sent with each
answer, and the page that draws them."""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import log_files, trace_views
from app.rag import tracing

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "frontend"))
import trace_view  # noqa: E402

app = FastAPI()
app.include_router(trace_views.router)
client = TestClient(app)

CALL = {"purpose": "answer", "model": "llama3", "at_ms": 1200.0, "wait_ms": 0.0, "wall_ms": 27000.0, "load_ms": 4.0,
        "prompt_eval_ms": 14000.0, "eval_ms": 12600.0, "prompt_tokens": 562, "output_tokens": 127, "tokens_per_s": 10.0,
        "status": "ok"}


def record(trace_id, user, tenant="acme", outcome="answered", hours_ago=1.0, total_ms=28000.0, **extra):
    return {"trace_id": trace_id, "started_at": (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat(),
            "outcome": outcome, "total_ms": total_ms, "output_tokens": 127, "llm_calls": [CALL], "errors": [],
            "attributes": {"user_id": user, "tenant_id": tenant, "question_sha256": "HASH", "question_chars": 20,
                           "versions": {"generator": "llama3", "injection_patterns_sha": "PATTERNS"}},
            "spans": [{"name": "layer1", "start_ms": 1.0, "duration_ms": 800.0, "status": "ok",
                       "attrs": {"action": "PASS", "final_risk": 0.1, "detector_scores": {"DETECTOR": 1}, "reasons": ["REASON"]}},
                      {"name": "layer2", "start_ms": 900.0, "duration_ms": 1.0, "status": "ok",
                       "attrs": {"status": "OK", "withheld": 2, "evidence": ["CHUNK_ID"]}},
                      {"name": "layer3", "start_ms": 1100.0, "duration_ms": 26900.0, "status": "ok", "attrs": {"decision": "PASS"}},
                      {"name": "layer3.generate", "start_ms": 1100.0, "duration_ms": 27100.0, "status": "ok"},
                      {"name": "layer3.verify", "start_ms": 28250.0, "duration_ms": 1200.0, "status": "ok"}], **extra}


def write(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)


@pytest.fixture()
def traces(trace_logs):
    write(trace_logs["traces"], [record("a1", "alice", hours_ago=30), record("b1", "bob", outcome="rejected_l3"),
                                 record("x1", "xena", tenant="other"), record("a2", "alice", outcome="blocked_l1", total_ms=50.0)])
    tracing.record_feedback("b1", "bob", "acme", "down")
    tracing.record_feedback("b1", "bob", "acme", "down", "incomplete")
    tracing.record_feedback("a1", "alice", "acme", "up")
    return trace_logs


def ids(headers, **params):
    r = client.get("/traces", headers=headers, params={"hours": 48, **params})
    assert r.status_code == 200, r.text
    return [t["trace_id"] for t in r.json()["traces"]]


# ---- who sees what ------------------------------------------------------------------------------------------

def test_each_role_sees_only_its_own_scope(users, traces):
    assert sorted(ids(users.headers("alice", tenant="acme"))) == ["a1", "a2"]
    assert sorted(ids(users.headers("tina", role="tenant_admin", tenant="acme"))) == ["a1", "a2", "b1"]
    assert sorted(ids(users.headers("root", role="super_admin", tenant="acme"))) == ["a1", "a2", "b1", "x1"]


def test_login_is_required(traces):
    for path in ("/traces", "/traces/summary", "/traces/a1"):
        assert client.get(path).status_code == 401


def test_a_trace_outside_the_scope_looks_like_one_that_does_not_exist(users, traces):
    alice, tina = users.headers("alice", tenant="acme"), users.headers("tina", role="tenant_admin", tenant="acme")
    missing = client.get("/traces/nope", headers=alice)
    assert missing.status_code == 404
    for headers, other in ((alice, "b1"), (tina, "x1")):
        r = client.get(f"/traces/{other}", headers=headers)
        assert (r.status_code, r.json()) == (404, missing.json())


def test_the_summary_counts_only_the_callers_scope(users, traces):
    r = client.get("/traces/summary", headers=users.headers("alice", tenant="acme"), params={"hours": 48}).json()
    assert r["requests"] == 2 and r["outcomes"] == {"answered": 1, "blocked_l1": 1} and r["ratings"] == {"up": 1, "down": 0}


def test_hashes_chunk_ids_and_detector_details_are_never_sent(users, traces):
    root, alice = users.headers("root", role="super_admin"), users.headers("alice", tenant="acme")
    admin, own = client.get("/traces/a1", headers=root), client.get("/traces/a1", headers=alice)
    for text in (admin.text, own.text, client.get("/traces", headers=root).text):
        for secret in ("HASH", "CHUNK_ID", "DETECTOR", "REASON", "PATTERNS"):
            assert secret not in text
    assert admin.json()["decisions"]["layer2"] == {"status": "OK", "withheld": 2}
    assert "decisions" not in own.json(), "how much was withheld is for admins only"
    assert own.json()["timeline"]["llm_calls"][0]["tokens_per_s"] == 10.0


# ---- list, ratings, summary ---------------------------------------------------------------------------------

def test_filters_and_the_latest_rating(users, traces):
    tina = users.headers("tina", role="tenant_admin", tenant="acme")
    assert set(ids(tina, hours=24)) == {"b1", "a2"}
    assert ids(tina, outcome="rejected_l3") == ["b1"]
    assert ids(tina, rating="up") == ["a1"] and ids(tina, rating="none") == ["a2"]
    assert ids(tina, rating="down", reason="incomplete") == ["b1"], "the later record, with the reason, counts"
    body = client.get("/traces", headers=tina, params={"hours": 48, "limit": 1}).json()
    assert body["matched"] == 3 and len(body["traces"]) == 1
    assert client.get("/traces", headers=tina, params={"rating": "sideways"}).status_code == 422


def test_summary_per_stage_and_over_time(users, traces):
    tina = users.headers("tina", role="tenant_admin", tenant="acme")
    r = client.get("/traces/summary", headers=tina, params={"hours": 48}).json()
    layer1 = next(s for s in r["stages"] if s["stage"] == "layer1")
    assert (layer1["requests"], layer1["p50"], layer1["p95"]) == (3, 800.0, 800.0)
    assert sum(b["requests"] for b in r["over_time"]) == 3 and r["over_time"][0]["tokens_per_s_p50"] == 10.0
    assert r["ratings"] == {"up": 1, "down": 1} and r["reasons"] == {"incomplete": 1}


def test_requests_in_the_latest_archive_are_still_listed(users, traces):
    assert log_files.rotate_if_needed(str(traces["traces"]), limit=1)
    write(traces["traces"], [record("a3", "alice")])
    assert set(ids(users.headers("alice", tenant="acme"))) == {"a1", "a2", "a3"}


def test_no_traces_and_tracing_switched_off(users, monkeypatch):
    alice = users.headers("alice", tenant="acme")
    empty = client.get("/traces/summary", headers=alice).json()
    assert empty["enabled"] and empty["requests"] == 0 and empty["total_ms"] == {"p50": None, "p95": None}
    monkeypatch.setenv("TRACE_LOG", "off")
    assert client.get("/traces", headers=alice).json() == {"enabled": False, "matched": 0, "traces": []}


# ---- the timeline -------------------------------------------------------------------------------------------

def test_an_answer_carries_its_timeline_without_span_details():
    trace = tracing.Trace("q", user_id="alice", versions={"generator": "llama3", "injection_patterns_sha": "p"})
    with trace.span("layer2") as sp:
        sp.set(withheld=3)
    timeline = trace.summary()["timeline"]
    assert set(timeline["spans"][0]) == {"name", "start_ms", "duration_ms", "status"}
    assert timeline["versions"] == {"generator": "llama3"} and "withheld" not in json.dumps(timeline)


def test_the_model_call_replaces_the_step_that_contains_it():
    rows = trace_view.timeline_rows(tracing.timeline(record("t", "alice")))
    assert [r["step"] for r in rows] == ["Layer 1 check", "Layer 2 check", "Read prompt", "Write", "Verify claims"]
    write_row = rows[3]
    assert (write_row["kind"], write_row["label"]) == (trace_view.MODEL, "12.6 s")
    assert write_row["start"] == pytest.approx(15.204) and write_row["end"] == pytest.approx(27.804)


def test_waiting_loading_and_failed_calls_are_shown():
    slow = {**CALL, "wait_ms": 900.0, "load_ms": 5000.0}
    failed = {"purpose": "chart", "at_ms": 40000.0, "wall_ms": 700.0, "wait_ms": 0.0, "status": "error"}
    steps = [r["step"] for r in trace_view.timeline_rows({"spans": [], "llm_calls": [slow, failed]})]
    assert steps == ["Wait for model", "Load model", "Read prompt", "Write", "Model call (chart)"]
    assert trace_view.timeline_rows({}) == []


# ---- the page -----------------------------------------------------------------------------------------------

def _page(fake_api):
    import trace_view
    trace_view.render_traces_page(fake_api, lambda r: r.text, {"incomplete": "Incomplete"}, show_tenant=True)


def test_the_admin_page_renders_with_data_filters_and_none(users, traces):
    from streamlit.testing.v1 import AppTest
    headers = users.headers("root", role="super_admin")

    def fake_api(method, path, timeout=None, **kwargs):
        return client.request(method, path, headers=headers, **kwargs)

    page = AppTest.from_function(_page, kwargs={"fake_api": fake_api}, default_timeout=30).run()
    assert not page.exception and not page.error
    assert [m.value for m in page.metric][0] == "4"
    table = page.dataframe[-1].value
    assert len(table) == 4 and "Tenant" in table.columns
    page.selectbox(key="tr_rating").select("down").run()
    assert not page.exception and len(page.dataframe[-1].value) == 1
    assert page.dataframe[-1].value["Reason"][0] == "Incomplete"
    page.selectbox(key="tr_outcome").select("error").run()
    assert not page.exception and any("No requests match" in i.value for i in page.info)


def test_every_reason_and_outcome_has_a_label():
    from app.monitoring import OUTCOMES
    assert set(trace_view.OUTCOMES) == set(OUTCOMES)
