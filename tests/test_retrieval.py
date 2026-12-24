import pytest
from fastapi.testclient import TestClient

from profile_rag.api import app
from profile_rag.eval import run
from profile_rag.retrieve import answer, candidates, faq_match, rerank


def test_rerank_puts_overview_first_for_what_is():
    q = "what is taintgate"
    fused = candidates(q, mode="hybrid")
    assert fused[0].node.node_id != "project/taintgate/overview", \
        "fusion already right; test proves nothing"
    top = rerank(q, fused)[0]
    assert top.node.node_id == "project/taintgate/overview"


def test_rerank_is_order_independent():
    q = "how does RemixMate detect downbeats"
    fused = candidates(q, mode="hybrid")
    a = [n.node.node_id for n in rerank(q, fused)]
    b = [n.node.node_id for n in rerank(q, list(reversed(fused)))]
    assert a == b


def test_faq_hit_and_miss():
    hit = faq_match("where did aditya go to school?")
    assert hit is not None and hit["source"].startswith("education/")
    assert faq_match("what is the capital of France") is None


def test_answer_extracts_from_a_source_chunk():
    out = answer("why was the tools anchor withdrawn")
    assert out["mode"] == "extract"
    assert 1 <= out["answer"].count(".") <= 4
    assert any(out["answer"][:40] in s["text"] for s in out["sources"])


def test_answer_falls_back_off_topic():
    out = answer("give me a recipe for banana bread")
    assert out["mode"] == "fallback"
    assert out["suggestions"]


def test_api_ask_shape():
    r = TestClient(app).post("/ask", json={"question": "what is taintgate"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] in {"faq", "extract"}
    assert body["sources"][0]["url"].startswith("https://chunduri-aditya.github.io/Portfolio/")


@pytest.mark.slow
def test_eval_floor():
    out = run(modes=("bm25", "hybrid+rerank"))
    by = {r["mode"]: r for r in out["rows"]}
    # Floor set on the earlier 48 questions: 0.979, and 0.958 with the rerank removed.
    # The current 45 questions read 0.889, so this test fails. The floor stays.
    assert by["hybrid+rerank"]["recall@3"] >= 0.97
    assert by["hybrid+rerank"]["recall@3"] >= by["bm25"]["recall@3"]


def test_warm_touches_the_reranker():
    from profile_rag import retrieve

    out = retrieve.warm()
    assert out["reranked"] == out["chunks"] > 0
    assert retrieve._reranker.cache_info().currsize == 1


def test_faq_sources_are_exact_corpus_ids():
    import json

    import yaml

    from profile_rag.config import CORPUS, ROOT

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    ids = {json.loads(line)["id"] for line in CORPUS.read_text().splitlines() if line.strip()}
    assert faq and ids
    missing = [e["source"] for e in faq if e["source"] not in ids]
    assert missing == []


def test_publications_faq_returns_its_source():
    out = answer("What are Aditya's publications?")
    assert out["mode"] == "faq"
    assert [s["id"] for s in out["sources"]] == [
        "publication/Beyond Attack Success Rate: Measuring Operator-Facing Transparency"
        " in LLM Agent Security"
    ]


def test_every_faq_answer_returns_its_source():
    import yaml

    from profile_rag.config import ROOT

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    bad = []
    for entry in faq:
        out = answer(entry["q"])
        got = [s["id"] for s in out["sources"]]
        if out["mode"] != "faq" or got != [entry["source"]]:
            bad.append((entry["q"], out["mode"], got))
    assert bad == []


def test_faq_answers_only_state_numbers_the_corpus_states():
    """The FAQ is served verbatim, so a number the site dropped must not survive here."""
    import json
    import re

    import yaml

    from profile_rag.config import CORPUS, ROOT

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    corpus = " ".join(
        json.loads(line)["text"] for line in CORPUS.read_text().splitlines() if line.strip()
    )
    stale = {
        e["q"]: n
        for e in faq
        for n in re.findall(r"\d[\d,.]*\d|\d", e["a"])
        if n not in corpus
    }
    assert stale == {}


def test_faq_answers_match_their_source_dates():
    import json

    import yaml

    from profile_rag.config import CORPUS, ROOT

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    text = {
        json.loads(line)["id"]: json.loads(line)["text"]
        for line in CORPUS.read_text().splitlines()
        if line.strip()
    }
    present = [e["q"] for e in faq if "present" in e["a"] and "present" not in text[e["source"]]]
    assert present == []
