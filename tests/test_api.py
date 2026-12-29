from fastapi.testclient import TestClient

from profile_rag import api

ORIGIN = "https://chunduri-aditya.github.io"


def client():
    return TestClient(api.app)


def test_health_reports_index_identity():
    body = client().get("/health").json()
    assert body["ok"] is True
    assert body["chunks"] > 300
    assert len(body["corpus_sha256"]) == 64
    assert body["indexed"] == body["chunks"]


def test_health_is_not_ok_when_the_index_is_not_the_corpus(monkeypatch):
    monkeypatch.setattr(api, "indexed_count", lambda: 12)
    body = client().get("/health").json()
    assert body["ok"] is False
    assert body["indexed"] == 12 and body["chunks"] > 300


def test_question_length_allow_and_deny():
    c = client()
    assert c.post("/ask", json={"question": "x" * 500}).status_code == 200
    assert c.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_cors_allows_portfolio_and_blocks_others():
    c = client()
    ok = c.options("/ask", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == ORIGIN
    bad = c.options("/ask", headers={"Origin": "https://evil.example",
                                     "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_rate_limit_allow_then_deny():
    api.limiter.reset()
    c = TestClient(api.app)
    codes = [c.post("/ask", json={"question": "what is taintgate"}).status_code
             for _ in range(api.RATE_PER_MINUTE + 1)]
    assert codes[: api.RATE_PER_MINUTE] == [200] * api.RATE_PER_MINUTE
    assert codes[-1] == 429
    api.limiter.reset()


def test_extra_origins_env_extends_allowlist(monkeypatch):
    import importlib

    monkeypatch.setenv("PROFILE_RAG_EXTRA_ORIGINS", "http://127.0.0.1:8899, https://preview.example")
    fresh = importlib.reload(api)
    try:
        c = TestClient(fresh.app)
        ok = c.options("/ask", headers={"Origin": "http://127.0.0.1:8899",
                                        "Access-Control-Request-Method": "POST"})
        assert ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8899"
        bad = c.options("/ask", headers={"Origin": "https://evil.example",
                                     "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in bad.headers
    finally:
        monkeypatch.delenv("PROFILE_RAG_EXTRA_ORIGINS")
        importlib.reload(api)


def test_the_front_page_is_one_file_that_loads_nothing_from_elsewhere():
    import re

    r = client().get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    page = r.text
    # Answer text goes in with textContent, so a "<" in the site's text stays a "<".
    assert "innerHTML" not in page and "textContent" in page
    assert not re.search(r"""\bsrc\s*=|<link[^>]+href\s*=\s*["']?(?:https?:)?//|@import""", page)
    for path in ("/ask", "/suggestions"):
        assert f'"{path}"' in page


def rate_key(forwarded: str | None) -> str:
    from starlette.requests import Request

    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded is not None else []
    return api.client_key(Request({"type": "http", "headers": headers, "client": ("10.0.0.9", 1)}))


def test_rate_limit_ignores_the_forwarded_header_by_default():
    assert api.TRUSTED_PROXY_HOPS == 0
    assert rate_key("203.0.113.7") == rate_key(None) == "10.0.0.9"


def test_rate_limit_counts_the_visitor_behind_a_trusted_proxy(monkeypatch):
    monkeypatch.setattr(api, "TRUSTED_PROXY_HOPS", 1)
    assert rate_key("203.0.113.7") == "203.0.113.7"
    # The proxy adds the last entry. A visitor can only make up the ones before it.
    assert rate_key("1.1.1.1, 203.0.113.7") == rate_key("2.2.2.2,203.0.113.7") == "203.0.113.7"
    assert rate_key(None) == rate_key("") == "10.0.0.9"
    monkeypatch.setattr(api, "TRUSTED_PROXY_HOPS", 2)
    assert rate_key("1.1.1.1, 203.0.113.7, 10.1.1.1") == "203.0.113.7"
    assert rate_key("203.0.113.7") == "10.0.0.9"


def test_two_visitors_behind_one_proxy_do_not_share_the_limit(monkeypatch):
    monkeypatch.setattr(api, "TRUSTED_PROXY_HOPS", 1)
    monkeypatch.setattr(api, "answer", lambda q: {"mode": "fallback"})
    api.limiter.reset()
    c = client()

    def ask(visitor: str) -> int:
        return c.post("/ask", json={"question": "x"},
                      headers={"x-forwarded-for": visitor}).status_code

    assert [ask("203.0.113.7") for _ in range(api.RATE_PER_MINUTE + 1)][-1] == 429
    assert ask("203.0.113.8") == 200
    assert ask("6.6.6.6, 203.0.113.7") == 429
    api.limiter.reset()
