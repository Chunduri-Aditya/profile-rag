"""Retrieval eval.  uv run python -m profile_rag.eval

Reports recall@1, recall@3 and MRR per mode over eval/questions.jsonl, plus the
FAQ hit rate. A hit is any returned id that starts with an expected prefix.
Then checks on the live answer path: questions the site cannot answer
(eval/unanswerable.jsonl), "does he know X" for each skill the site lists, and the
same for skills it does not list (eval/unlisted_skills.jsonl). Last, whether the text of an
answer says what it must (eval/answers.jsonl).
"""
import json
import re
import sys

from . import config
from .retrieve import answer, candidates, faq_match, rerank, skill_items

MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")


def load_bank() -> list[dict]:
    with (config.ROOT / "eval" / "questions.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def ranked_ids(q: str, mode: str) -> list[str]:
    if mode == "hybrid+rerank":
        nodes = rerank(q, candidates(q, mode="hybrid"))
    else:
        nodes = candidates(q, mode=mode)
    return [n.node.node_id for n in nodes]


def score(bank: list[dict], mode: str) -> dict:
    r1 = r3 = rr = 0.0
    for item in bank:
        ids = ranked_ids(item["q"], mode)
        rank = next(
            (i for i, cid in enumerate(ids) if any(cid.startswith(p) for p in item["expect"])),
            None,
        )
        if rank is not None:
            rr += 1 / (rank + 1)
            r3 += rank < 3
            r1 += rank == 0
    n = len(bank)
    return {"mode": mode, "n": n, "recall@1": r1 / n, "recall@3": r3 / n, "mrr": rr / n}


def faq_hits(bank: list[dict]) -> float:
    return sum(faq_match(item["q"]) is not None for item in bank) / len(bank)


def wrongly_answered() -> tuple[list[str], int]:
    """Questions the site cannot answer that got an answer anyway, and how many were asked."""
    with (config.ROOT / "eval" / "unanswerable.jsonl").open() as f:
        qs = [json.loads(line)["q"] for line in f if line.strip()]
    return [q for q in qs if answer(q)["mode"] != "fallback"], len(qs)


def unlisted_answered() -> tuple[list[str], list[str]]:
    """ "Does he know X" that got an answer though no skills list or project tag names X, and
    all that were asked."""
    with (config.ROOT / "eval" / "unlisted_skills.jsonl").open() as f:
        qs = [json.loads(line)["q"] for line in f if line.strip()]
    return [q for q in qs if answer(q)["mode"] != "fallback"], qs


def skills_missed() -> tuple[list[str], int]:
    """Listed skills that "does he know X" does not name in its answer, and how many are listed."""
    with config.CORPUS.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    skills = [s for r in rows if r["section"] == "skills" for s in skill_items(r["text"])]

    def named(skill: str) -> bool:
        text = answer(f"does he know {skill}")["answer"] or ""
        return bool(re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", text, re.IGNORECASE))

    return [s for s in skills if not named(s)], len(skills)


def answers_missing() -> tuple[list[str], int]:
    """Questions whose answer leaves out the words it must say (eval/answers.jsonl), and how
    many were asked. The other scores rate which passage is found, not the text shown."""
    with (config.ROOT / "eval" / "answers.jsonl").open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r["q"] for r in rows
            if r["must_say"].lower() not in (answer(r["q"])["answer"] or "").lower()], len(rows)


def run(modes=MODES) -> dict:
    bank = load_bank()
    rows = [score(bank, m) for m in modes]
    return {"rows": rows, "faq_hit_rate": faq_hits(bank)}


if __name__ == "__main__":
    out = run()
    print(f"{'mode':16} {'n':>3} {'r@1':>6} {'r@3':>6} {'mrr':>6}")
    for r in out["rows"]:
        print(f"{r['mode']:16} {r['n']:>3} {r['recall@1']:6.3f} {r['recall@3']:6.3f} "
              f"{r['mrr']:6.3f}")
    print(f"faq hit rate on bank: {out['faq_hit_rate']:.3f}")
    wrong, n = wrongly_answered()
    print(f"unanswerable questions given an answer: {len(wrong)} of {n} {wrong}")
    missed, n = skills_missed()
    print(f"listed skills named by 'does he know X': {n - len(missed)} of {n}, missed: {missed}")
    answered, asked = unlisted_answered()
    print(f"unlisted skills given an answer: {len(answered)} of {len(asked)} {answered}")
    missing, n = answers_missing()
    print(f"answers that say the expected words: {n - len(missing)} of {n} (written by an agent "
          f"after the code, not an independent score), missed: {missing}")
    sys.exit(0)
