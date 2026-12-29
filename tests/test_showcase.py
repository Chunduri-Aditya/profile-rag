"""The demo page and the README quote the program. These tests fail when the two drift apart."""
import json
import re
from html import unescape

import yaml

from profile_rag.config import CORPUS, ROOT
from profile_rag.retrieve import skill_items

SHOWCASE = ROOT / "docs" / "showcase"
PAGE = (SHOWCASE / "index.html").read_text()
README = (ROOT / "README.md").read_text()


def newest(kind: str) -> str:
    """The saved output of that kind with the highest number, such as evidence/22-demo.txt."""
    files = (SHOWCASE / "evidence").glob(f"[0-9]*-{kind}.txt")
    return max(files, key=lambda p: int(p.name.split("-")[0])).read_text()


def test_every_output_on_the_page_is_in_the_saved_output():
    outputs = [unescape(x) for x in re.findall(r"<pre>(.*?)</pre>", PAGE, re.DOTALL)]
    assert len(outputs) >= 8
    saved = newest("demo") + newest("everyday-questions")
    assert [x for x in outputs if f"\n{x}\n" not in saved] == []


def test_page_and_readme_links_lead_to_files_that_exist():
    links = [(SHOWCASE, x) for x in re.findall(r'href="([^"]+)"', PAGE)]
    links += [(ROOT, x) for x in re.findall(r"\]\(([^)]+)\)", README)]
    local = [(base / x) for base, x in links if not x.startswith(("https://", "#"))]
    assert len(local) >= 8
    assert [str(p.relative_to(ROOT)) for p in local if not p.exists()] == []


def test_the_page_loads_nothing_from_elsewhere():
    assert not re.search(r"<(?:script|img|iframe|link)\b|\bsrc\s*=|@import|url\(", PAGE)


def test_counts_in_the_readme_match_the_files():
    def lines(name: str) -> int:
        return len([x for x in (ROOT / "eval" / name).read_text().splitlines() if x.strip()])

    rows = [json.loads(x) for x in CORPUS.read_text().splitlines() if x.strip()]
    skills = sum(len(skill_items(r["text"])) for r in rows if r["section"] == "skills")
    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    text = " ".join(README.split())
    for quoted in (
        f"one of the {len(faq)} in `faq.yaml`",
        f"`eval/questions.jsonl` holds {lines('questions.jsonl')} self written questions",
        f"Of the {lines('unanswerable.jsonl')} questions in `eval/unanswerable.jsonl`",
        f"each of the {skills} skills the site lists",
        f"the {lines('unlisted_skills.jsonl')} skills in `eval/unlisted_skills.jsonl`",
    ):
        assert quoted in text, quoted
