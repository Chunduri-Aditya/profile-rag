"""Time the start and 30 answers on this computer.  uv run python scripts/bench.py

Build the index first (uv run python -m profile_rag.build).
"""
import json
import time
from statistics import median

from profile_rag.config import ROOT
from profile_rag.retrieve import answer, warm


def main() -> None:
    t0 = time.perf_counter()
    warm()
    print(f"start: {time.perf_counter() - t0:.2f} s (two search models and the index)")

    lines = (ROOT / "eval" / "questions.jsonl").read_text().splitlines()[:30]
    times: dict[str, list[float]] = {"prepared": [], "searched": []}
    for line in lines:
        question = json.loads(line)["q"]
        t0 = time.perf_counter()
        out = answer(question)
        kind = "prepared" if out["mode"] == "faq" else "searched"
        times[kind].append((time.perf_counter() - t0) * 1000)
    for kind, ms in times.items():
        print(f"{kind} answers: {len(ms)}, median {median(ms):.0f} ms, slowest {max(ms):.0f} ms")
    print("These times are for this computer, not the free host.")


if __name__ == "__main__":
    main()
