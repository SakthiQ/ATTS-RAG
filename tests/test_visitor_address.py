"""The console passes the visitor's address on, so log-in limits count the visitor and not the console."""
import ast
import importlib.util
import pathlib

import pytest
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app.main import app

FRONTEND = pathlib.Path(__file__).resolve().parents[1] / "frontend"
spec = importlib.util.spec_from_file_location("visitor", FRONTEND / "visitor.py")
visitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visitor)
PASSWORD = "correct horse battery"


@pytest.mark.parametrize("values, address", [
    (["203.0.113.9"], "203.0.113.9"),
    (["1.2.3.4, 203.0.113.9"], "203.0.113.9"),     # the visitor sent the first one
    (["1.2.3.4", "203.0.113.9"], "203.0.113.9"),   # the same as two header lines
    (["2001:db8::1"], "2001:db8::1"),
    ([], None), ([""], None), (["not an address"], None), (["203.0.113.9, junk\r\nX-Evil: 1"], None),
])
def test_only_the_address_written_by_our_proxy_is_used(monkeypatch, values, address):
    monkeypatch.setenv("ATTS_BEHIND_PROXY", "1")
    assert visitor.forwarded_for(values) == ({"X-Forwarded-For": address} if address else {})


def test_without_a_proxy_the_header_is_ignored(monkeypatch):
    monkeypatch.delenv("ATTS_BEHIND_PROXY", raising=False)
    assert visitor.forwarded_for(["203.0.113.9"]) == {}


def login(client, password, address):
    return client.post("/auth/login", json={"username": "owner", "password": password},
                       headers={"X-Forwarded-For": address}).status_code


def test_a_stranger_cannot_lock_the_owner_out(users):
    users.create("owner", password=PASSWORD)
    # the API as uvicorn runs it: the forwarded address counts when it comes from this machine, where the console is
    console = TestClient(ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1"), client=("127.0.0.1", 50000))
    assert [login(console, "wrong password", "203.0.113.9") for _ in range(6)] == [401] * 5 + [429]
    assert login(console, PASSWORD, "203.0.113.9") == 429
    assert login(console, PASSWORD, "198.51.100.7") == 200


def test_a_forged_address_from_another_machine_does_not_count(users):
    users.create("owner", password=PASSWORD)
    outsider = TestClient(ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1"), client=("203.0.113.9", 50000))
    assert [login(outsider, "wrong password", f"198.51.{i}.7") for i in range(6)] == [401] * 5 + [429]


def test_every_call_of_the_console_to_the_api_sends_the_headers():
    tree = ast.parse((FRONTEND / "streamlit_app.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "requests"]
    missing = [n.lineno for n in calls if not any(k.arg == "headers" for k in n.keywords)
               and "/health" not in ast.unparse(n)]
    assert len(calls) >= 9 and missing == []
