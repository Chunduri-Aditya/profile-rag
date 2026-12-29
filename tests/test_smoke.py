from fastapi.testclient import TestClient

from profile_rag.api import app


def test_thin_path(built_index):
    assert built_index.startswith("indexed ")
    assert int(built_index.split()[1]) > 300
    r = TestClient(app).post("/ask", json={"question": "what is Agent Shield"})
    assert r.status_code == 200, r.text
    top = r.json()["sources"][0]
    print("TOP:", top["id"], top["score"])
    assert top["id"].startswith("project/agent-shield/")


def test_build_shows_no_progress_bar(build_run):
    assert "Finding newlines" not in build_run.stderr


def test_container_starts_without_developer_tools_network_or_root():
    from profile_rag.config import ROOT

    lines = (ROOT / "Dockerfile").read_text().splitlines()
    env = " ".join(line for line in lines if line.startswith("ENV "))
    assert "UV_NO_DEV=1" in env
    cmd = [line for line in lines if line.startswith("CMD ")]
    # "uv run" syncs the packages first, which can reach for the network at every start.
    assert len(cmd) == 1 and '"uv"' not in cmd[0] and "/app/.venv/bin/uvicorn" in cmd[0]
    users = [i for i, line in enumerate(lines) if line.startswith("USER ")]
    assert users and lines[users[-1]].split()[1] not in ("root", "0")
    assert users[-1] < lines.index(cmd[0])
