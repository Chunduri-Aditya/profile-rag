import subprocess
import sys


def run(*args):
    return subprocess.run([sys.executable, "-m", "profile_rag.ask", *args],
                          capture_output=True, text=True)


def test_cli_answers_and_cites(built_index):
    r = run("what is Agent Shield")
    assert r.returncode == 0, r.stderr[-500:]
    assert "Inspect AI" in r.stdout and "work/agent-shield/" in r.stdout
    assert "MockLLM" not in r.stdout + r.stderr


def test_cli_fallback_exits_nonzero(built_index):
    r = run("banana bread recipe")
    assert r.returncode == 1
    assert "No answer on the site" in r.stdout


def test_installed_command_answers_and_exits_zero(built_index):
    from pathlib import Path

    cmd = Path(sys.executable).with_name("profile-rag")
    r = subprocess.run([str(cmd), "what is Agent Shield"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    assert "Inspect AI" in r.stdout


def test_cli_says_which_prepared_question_it_answers(built_index):
    r = run("does he have a PhD")
    assert r.returncode == 0, r.stderr[-500:]
    assert "Prepared answer to: What degree does Aditya have?" in r.stdout


def test_cli_prints_one_line_per_listed_project(built_index):
    r = run("what is his best project")
    assert r.returncode == 0, r.stderr[-500:]
    lines = r.stdout.splitlines()
    assert lines[0] == "The site does not rank them."
    site = "https://chunduri-aditya.github.io/Portfolio"
    assert f"traderbot  {site}/work/traderbot/" in lines
    assert sum(site in line for line in lines) == 17
    assert "[project]" not in r.stdout


def test_cli_prints_the_skills_and_not_only_their_headings(built_index):
    out = run("skills").stdout
    assert "Data & Retrieval: SQL, ChromaDB" in out
    assert out.count("#skills") == 6


def test_cli_marks_the_quoted_page_and_prints_each_link_once(built_index):
    out = run("does traderbot trade with real money").stdout
    url = "https://chunduri-aditya.github.io/Portfolio/work/traderbot/"
    assert out.count(url) == 1
    assert f"  quoted from  [project] traderbot  {url}" in out.splitlines()
    lines = run("MLflow experiments").stdout.splitlines()
    links = [line for line in lines if "https://" in line]
    assert links[0].startswith("  quoted from  [experience] ")
    assert len(links) > 1 and all(line.startswith("  see also  [") for line in links[1:])


def test_cli_does_not_call_a_prepared_answer_a_quote(monkeypatch, capsys):
    from profile_rag import ask

    page = {"section": "experience", "title": "First job", "url": "https://example.org/#work"}
    monkeypatch.setattr(ask, "answer", lambda q: {
        "mode": "faq", "matched_question": "Where?", "answer": "Two places.",
        "sources": [page, {**page, "title": "Second job"}],
    })
    assert ask.main(["where"]) == 0
    links = [line for line in capsys.readouterr().out.splitlines() if "https://" in line]
    assert links == ["  source  [experience] First job  https://example.org/#work"]


def test_cli_calls_every_page_of_a_prepared_answer_a_source(monkeypatch, capsys):
    from profile_rag import ask

    page = {"section": "education", "title": "First school", "url": "https://example.org/one"}
    monkeypatch.setattr(ask, "answer", lambda q: {
        "mode": "faq", "matched_question": "Where?", "answer": "Two places.",
        "sources": [page, {**page, "title": "Second school", "url": "https://example.org/two"}],
    })
    assert ask.main(["where"]) == 0
    links = [line for line in capsys.readouterr().out.splitlines() if "https://" in line]
    assert links == ["  source  [education] First school  https://example.org/one",
                     "  source  [education] Second school  https://example.org/two"]


def test_bench_reports_start_and_answer_times(built_index):
    import re

    from profile_rag.config import ROOT

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "bench.py")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    assert re.search(r"start: \d+\.\d\d s", r.stdout)
    for kind in ("prepared", "searched"):
        assert re.search(rf"{kind} answers: \d+, median \d+ ms, slowest \d+ ms", r.stdout)
    assert "not the free host" in r.stdout
