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
    # The current 45 questions read 0.933, so this test fails. The floor stays.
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
    named = [i for e in faq for i in (e["source"], *e.get("more_sources", []))]
    assert [i for i in named if i not in ids] == []


def test_publications_faq_returns_its_source():
    out = answer("What are Aditya's publications?")
    assert out["mode"] == "faq"
    assert [s["id"] for s in out["sources"]] == [
        "publication/Beyond Attack Success Rate: Measuring Operator-Facing Transparency"
        " in LLM Agent Security",
        "project/agent-shield/evidence/21",
        "publication/Wind Power Analysis Using Machine Learning in Wind Turbines",
    ]


def test_every_faq_answer_returns_its_source():
    import yaml

    from profile_rag.config import ROOT

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    bad = []
    for entry in faq:
        out = answer(entry["q"])
        got = [s["id"] for s in out["sources"]]
        if out["mode"] != "faq" or got != [entry["source"], *entry.get("more_sources", [])]:
            bad.append((entry["q"], out["mode"], got))
    assert bad == []


# In an answer but in none of the stored site text its sources hold. Each needs a reason, and a
# word that the site text gains must leave this list.
NOT_IN_THE_SOURCES = {
    "What is Agent Shield?": {"MIT", "License"},  # the stored site text names no licence
    # Starts the title of the second preprint, which the stored site text does not have yet.
    "What are Aditya's publications?": {"Did"},
    "What is taintgate?": {"AI"},  # the site says "coding agent", without "AI"
}


def test_every_name_and_number_in_a_prepared_answer_is_in_its_sources():
    """A reader who opens the links must find what the answer says. A word that starts a sentence
    is skipped, because its capital letter may mean nothing."""
    import json
    import re

    import yaml

    from profile_rag.config import CORPUS, ROOT

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    site = {r["id"]: f"{r['title']} {r['text']}" for r in rows}
    number_words = "two three four five six seven eight nine ten second third fourth fifth".split()
    unstated = {}
    for e in faq:
        text = " ".join(site[i] for i in (e["source"], *e.get("more_sources", [])))
        for sentence in re.split(r"(?<=[.?!])\s+", e["a"]):
            for i, word in enumerate(re.findall(r"[\w+]+(?:[./-][\w+]+)*", sentence)):
                named = i > 0 and (word[0].isupper() or word in number_words)
                if (named or re.search(r"\d", word)) and not re.search(
                    rf"(?<!\w){re.escape(word)}(?!\w)", text
                ):
                    unstated.setdefault(e["q"], set()).add(word)
    assert unstated == NOT_IN_THE_SOURCES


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


def test_reranker_sees_which_project_a_chunk_belongs_to():
    # The chunk reads "Evidence: 132 test functions ..." and never names its project,
    # so without the title it scored under ANSWER_FLOOR and the visitor got no answer.
    # Since the site text of 2026-12-30 this test fails: the passage with the count, now
    # evidence/6, is no longer among the six candidates, and a passage about deny and allow
    # tests is quoted instead. The expectation stays.
    out = answer("how many tests does traderbot have")
    assert out["mode"] == "extract"
    assert out["sources"][0]["id"] == "project/traderbot/evidence/6"


@pytest.mark.parametrize(("question", "source"), [
    ("what are his publications", "publication/"),
    ("does he know PyTorch", "skills/ML & Modeling"),
    ("what vector databases has he used", "skills/Data & Retrieval"),
    ("where did he work", "experience/"),
    ("where has Aditya worked", "experience/"),
])
def test_visitor_questions_reach_the_right_faq_answer(question, source):
    out = answer(question)
    assert out["mode"] == "faq"
    assert out["sources"][0]["id"].startswith(source)


@pytest.mark.parametrize("question", [
    "who is he", "what did he do at Google", "does he know Rust", "what datasets has he used",
])
def test_pronoun_does_not_force_an_faq_match(question):
    assert faq_match(question) is None


def test_holdout_top_answer_floor():
    """Questions written before the title fix; 12 of 16 without it, 14 of 16 with it."""
    import json

    from profile_rag.config import ROOT
    from profile_rag.eval import score

    bank = [json.loads(x) for x in (ROOT / "eval" / "holdout.jsonl").read_text().splitlines()]
    assert score(bank, "hybrid+rerank")["recall@1"] >= 14 / 16


@pytest.mark.parametrize("question", [
    "did Aditya work at Google", "how old is Aditya", "does Aditya know Java",
    "what are Aditya's hobbies", "has Aditya managed a team",
])
def test_naming_him_does_not_turn_no_answer_into_his_bio(question):
    """The bio matches the name whatever is asked, so it used to clear the answer floor."""
    assert answer(question)["mode"] == "fallback"


@pytest.mark.parametrize(("question", "source"), [
    ("who is Aditya", "profile/identity"),
    ("tell me about Aditya", "profile/identity"),
    ("what is Aditya's background", "profile/identity"),
    ("how can I reach Aditya", "profile/identity"),
    ("does he know Python", "skills/ML & Modeling"),
    ("summarize Aditya's experience", "experience/"),
    ("what experience does he have with RAG", "skills/Data & Retrieval"),
])
def test_broad_questions_about_him_still_get_an_answer(question, source):
    out = answer(question)
    assert out["mode"] != "fallback"
    assert out["sources"][0]["id"].startswith(source)


def test_unanswerable_questions_rarely_get_an_answer():
    from profile_rag.eval import wrongly_answered

    wrong, n = wrongly_answered()
    assert n >= 100
    assert len(wrong) <= 3, wrong


def test_does_he_know_a_listed_skill():
    from profile_rag.eval import skills_missed

    missed, n = skills_missed()
    assert n >= 50
    assert missed == []


def test_short_passage_is_quoted_whole():
    # The cut to three sentences dropped the one that names the voice software.
    assert "Edge TTS" in answer("which voice synthesis does AkashicTree use")["answer"]


def test_transcript_privacy_question_is_answered():
    # Since the site text of 2026-12-30 this test fails: the passage on privacy alone is gone
    # from the site, "twin" now names another project, and the question gets no answer. The two
    # passages that still answer it are the ones the eval bank expects. The expectation stays.
    out = answer("how does twin handle privacy of transcripts")
    assert out["sources"], "no answer"
    assert out["sources"][0]["id"] in ("project/persona-rag/evidence/3",
                                       "project/persona-rag/decision/1")


def test_faq_answer_says_which_question_it_answers():
    assert answer("does he have a PhD")["matched_question"] == "What degree does Aditya have?"


def test_other_phrasings_are_not_shown_as_suggestions():
    import yaml

    from profile_rag.config import ROOT
    from profile_rag.retrieve import suggestions

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    assert suggestions() == [e["q"] for e in faq]
    for entry in faq:
        for phrase in entry.get("also", []):
            assert answer(phrase)["matched_question"] == entry["q"]


def test_dense_search_finds_the_true_nearest_passages():
    """The index graph differs at every start, so a search that skips some gives random answers."""
    import json

    import numpy as np

    from profile_rag import retrieve
    from profile_rag.config import ROOT

    stored = retrieve._store()._collection.get(include=["embeddings"])
    vecs, ids = np.array(stored["embeddings"]), np.array(stored["ids"])
    files = ("questions.jsonl", "holdout.jsonl", "unanswerable.jsonl")
    qs = [json.loads(x)["q"] for f in files for x in (ROOT / "eval" / f).read_text().splitlines()]
    missed = []
    for q in qs:
        dist = ((vecs - np.array(retrieve._embed().get_query_embedding(q))) ** 2).sum(1)
        nearest = set(ids[np.argsort(dist)[: retrieve.CANDIDATES]])
        if {n.node.node_id for n in candidates(q, mode="dense")} != nearest:
            missed.append(q)
    assert missed == []


@pytest.mark.parametrize("question", ["", "   ", "?", ".", "the", "a"])
def test_a_question_that_asks_nothing_gets_no_answer(question):
    out = answer(question)
    assert out["mode"] == "fallback"
    assert out["answer"] is None
    assert out["suggestions"]


def test_api_answers_a_lone_question_mark_with_the_fallback():
    r = TestClient(app).post("/ask", json={"question": "?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "fallback"
    assert body["sources"] == [] and body["suggestions"]


PROJECT_LISTS = [
    "projects", "list his projects", "what are his projects", "What are all his projects?",
    "what projects has Aditya built", "show me his projects", "show me his work",
    "what projects has he worked on", "what projects has he done", "what projects does he have",
    "what projects did he do", "which projects has he built", "which projects did he build",
    "what kind of projects has he built", "what are some of his projects", "show his projects",
    "projects he built", "what has he built", "What did Aditya build?", "what have you built",
    "can you list his projects, please?", "tell me about his projects",
    "how many projects has he built", "what projects has he completed", "What’s he built?",
    "name his projects", "what are the names of his projects", "what are his other projects",
    "what other projects does he have", "what else has he built", "how many projects are there",
    "name three of his projects", "could you list his projects", "what were his projects",
    "what are his past projects", "what are his previous projects", "what has he developed",
    "what projects has he worked on so far", "what projects are in his portfolio",
    "what projects are on his site", "what projects did he create", "what can he build",
    "show me the things he built", "tell me what he has built", "how many things has he built",
    "where are his projects", "Where can I see Aditya's projects?",
]
RANKED_LISTS = [
    "best project", "what is his best project", "what is his latest project",
    "newest project", "What is Aditya's favourite project?",
    "what are his main projects", "what are his top projects",
    "what are his notable projects", "what interesting projects has he built",
    "what's his best project",
    "what is his most impressive project", "what are his most impressive projects",
    "what is his most notable project", "what is his most recent project", "most recent project",
    "what is his most interesting project", "what is his most important project",
    "what is his most complex project", "what are his top 3 projects",
    "what are his 3 best projects", "what are his top three projects",
    "what are his major projects", "what projects has he worked on recently",
    "what was his last project",
]


@pytest.mark.parametrize("question", PROJECT_LISTS + RANKED_LISTS)
def test_asking_for_his_projects_lists_every_project(question):
    import json

    from profile_rag.config import CORPUS

    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    site = [r for r in rows if r["section"] == "project" and r["id"].endswith("/overview")]
    out = answer(question)
    assert out["mode"] == "extract"
    assert out["items"] == [{"title": r["title"], "url": r["url"]} for r in site]
    assert len({i["title"] for i in out["items"]}) == 18
    lines = out["answer"].split("\n")
    if question in RANKED_LISTS:
        assert lines.pop(0) == "The site does not rank them."
    assert lines == [r["title"] for r in site]
    assert "best" not in out["answer"].lower()
    urls = [s["url"] for s in out["sources"]]
    assert len(urls) == len(set(urls)) and set(urls) == {r["url"] for r in site}


SKILL_LISTS = [
    "skills", "his skills", "list his skills", "what are Aditya's skills?",
    "what skills does he have", "tell me his skills", "tell me about his skills",
    "what are his technical skills", "technical skills", "what is his skill set",
    "what skills does Aditya bring", "show his skills", "name his skills",
    "what other skills does he have",
]
RANKED_SKILL_LISTS = ["what are his key skills", "top skills", "what are his strongest skills",
                      "what are his most important skills", "top 5 skills"]


@pytest.mark.parametrize("question", SKILL_LISTS + RANKED_SKILL_LISTS)
def test_asking_for_his_skills_quotes_every_skills_passage(question):
    import json

    from profile_rag.config import CORPUS

    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    site = [r for r in rows if r["section"] == "skills"]
    out = answer(question)
    assert out["mode"] == "extract"
    assert len(site) == 6
    lines = out["answer"].split("\n")
    if question in RANKED_SKILL_LISTS:
        assert lines.pop(0) == "The site does not rank them."
    assert lines == [r["text"] for r in site]
    assert [i["title"] for i in out["items"]] == [r["title"] for r in site]
    assert len(out["sources"]) == 1


def test_which_projects_use_a_tool_reads_the_project_tags():
    out = answer("which projects use pytorch?")
    assert out["answer"].split("\n") == ["racket-vision", "blackbox_lab", "SpectraGuard",
                                         "MetaLearnML"]
    assert all(s["id"].endswith("/tags") for s in out["sources"])
    # "OWASP / MITRE ATLAS" is one entry on the site and two tags.
    assert answer("what projects use MITRE ATLAS")["answer"] == "Agent Shield"
    # "Docker" is a tag, "Dock" is not.
    assert "items" not in answer("which projects use Dock")


@pytest.mark.parametrize(("question", "projects"), [
    ("which projects use React", ["AI RemixMate"]),  # the tag is "React/TypeScript"
    ("which projects use sklearn", ["MetaLearnML"]),
    ("which projects use Llama", ["Freeze Gate"]),  # "Llama 3.1 8B"
    ("which project uses Node?", ["Company Agents"]),  # "Node.js"
    ("which of his projects use LangGraph", ["AI Health Journal", "Company Agents"]),
    ("what projects has Aditya built with PyTorch",
     ["racket-vision", "blackbox_lab", "SpectraGuard", "MetaLearnML"]),
])
def test_which_projects_use_a_tool_finds_other_forms_of_its_tag(question, projects):
    assert answer(question)["answer"].split("\n") == projects


@pytest.mark.parametrize("question", [
    "which projects use AWS", "what projects use AWS?", "which project uses AWS",
    "which of his projects use AWS", "what projects has he built with AWS",
    "which projects use AI",  # "Inspect AI" is the name of a tool, not a project that uses AI
])
def test_a_tool_no_project_tag_names_gets_no_answer(question):
    """The search quoted a line about a filter that missed an AWS key."""
    assert answer(question)["mode"] == "fallback"


def test_which_projects_use_more_than_one_word_can_still_search():
    out = answer("which projects use human approval")
    assert out["sources"][0]["id"] == "project/traderbot/overview"


def test_eval_questions_never_take_the_list_path():
    import json

    from profile_rag.config import ROOT
    from profile_rag.retrieve import _list_answer, _plain

    files = ("questions.jsonl", "holdout.jsonl", "unanswerable.jsonl")
    qs = [json.loads(x)["q"] for f in files for x in (ROOT / "eval" / f).read_text().splitlines()]
    assert len(qs) == 170
    assert [q for q in qs if _list_answer(_plain(q))] == []


@pytest.mark.parametrize("question", [
    "what projects did he do at USC", "what computer vision projects has he built",
    "what open source projects has he built", "how does he plan projects",
    "what mobile projects has he built", "what projects has he sold",
    "how did he build his projects", "what projects is he currently working on",
    "why did he build traderbot", "what did he build at Easley Dunn", "who built his projects",
    "which projects were never deployed", "what is the goal of the twin project",
    "what are his soft skills", "does he have leadership skills", "what skills did he use at USC",
    "what are his skills and projects", "what is his most starred GitHub project",
    "what do most of his projects use", "which project is he most proud of",
    "what projects has he shipped", "where did he build his projects", "what is his name",
    "what is the name of his thesis project", "what projects has he worked on at school",
    "what are you made of", "can he build things", "can he build a site", "did he build the site",
])
def test_a_question_about_some_of_them_does_not_get_the_whole_list(question):
    from profile_rag.retrieve import _list_answer, _plain

    assert _list_answer(_plain(question)) is None


def test_no_prepared_question_takes_the_list_path():
    import yaml

    from profile_rag.config import ROOT
    from profile_rag.retrieve import _list_answer, _plain

    faq = yaml.safe_load((ROOT / "faq.yaml").read_text())
    phrasings = [p for e in faq for p in (e["q"], *e.get("also", []))]
    assert [p for p in phrasings if _list_answer(_plain(p))] == []


@pytest.mark.parametrize(("word", "question"), [
    ("email", "How can I contact Aditya?"),
    ("contact", "How can I contact Aditya?"),
    ("linkedin", "How can I contact Aditya?"),
    ("github", "How can I contact Aditya?"),
    ("education", "Where did Aditya study?"),
    ("degree", "Where did Aditya study?"),
    ("experience", "Where has Aditya worked before?"),
    ("work", "Where has Aditya worked before?"),
    ("publications", "What are Aditya's publications?"),
    ("background", "Who is Aditya Chunduri?"),
    ("about", "Who is Aditya Chunduri?"),
    ("bio", "Who is Aditya Chunduri?"),
    ("job", "Where has Aditya worked before?"),
    ("jobs", "Where has Aditya worked before?"),
    ("current job", "Where has Aditya worked before?"),
    ("internship", "Where has Aditya worked before?"),
    ("internships", "Where has Aditya worked before?"),
    ("school", "Where did Aditya study?"),
    ("college", "Where did Aditya study?"),
    ("location", "Where is Aditya based?"),
    ("contact info", "How can I contact Aditya?"),
    ("papers", "What are Aditya's publications?"),
])
def test_one_word_reaches_the_prepared_answer(word, question):
    for asked in (word, f"His {word}?", f"Aditya's {word}"):
        out = answer(asked)
        assert out["mode"] == "faq"
        assert out["matched_question"] == question
        assert out["sources"] == [{**s, "score": 1.0} for s in answer(question)["sources"]]


@pytest.mark.parametrize("question", ["resume", "his resume", "CV", "Aditya's CV?"])
def test_the_site_text_holds_no_resume(question):
    assert answer(question)["mode"] == "fallback"


def test_help_shows_what_can_be_asked():
    out = answer("Help!")
    assert out["mode"] == "fallback"
    assert out["suggestions"]


@pytest.mark.parametrize("question", [
    "who is he?", "What does he do?", "what does Aditya do", "what does he do for a living",
    "what is his job",
])
def test_who_is_he_gets_the_bio(question):
    """ "What does he do" has only words that the search skips, so it read as a blank question."""
    assert answer(question)["matched_question"] == "Who is Aditya Chunduri?"


def test_a_skill_the_site_does_not_list_gets_no_answer():
    """The site has AWS only in a line about a filter that missed an AWS key; that was quoted."""
    import json
    import re

    from profile_rag.config import CORPUS
    from profile_rag.eval import unlisted_answered

    answered, asked = unlisted_answered()
    assert "does he know AWS" in asked and len(asked) >= 20
    assert answered == []
    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    lists = " ".join(r["text"] for r in rows
                     if r["section"] == "skills" or r["id"].endswith("/tags"))
    for q in asked:
        skill = re.escape(q.removeprefix("does he know "))
        assert not re.search(rf"(?<!\w){skill}(?![\w+#])", lists, re.IGNORECASE), q


@pytest.mark.parametrize(("question", "listed"), [
    ("does he know C", "C"),
    ("does he know C++?", "C++"),
    ("has he used Segmentation", "Segmentation"),
    ("is he familiar with Tool Use", "Tool Use"),
    ("did he use YOLO before", "YOLO"),
    ("does Aditya have experience with SQL", "SQL"),
    ("does he have any experience in the React", "React/TypeScript"),
    ("does he know bash", "Bash scripts"),
    ("has he worked with Postgres", "PostgreSQL"),
    ("does he use sklearn", "Scikit-learn"),
])
def test_does_he_know_quotes_the_skills_list_that_names_it(question, listed):
    from profile_rag.retrieve import skill_items

    out = answer(question)
    assert out["mode"] == "extract"
    assert out["sources"][0]["section"] == "skills"
    assert out["answer"] == out["sources"][0]["text"]
    assert listed in skill_items(out["answer"])


@pytest.mark.parametrize(("question", "title"), [
    ("does he know LLMs", "LLM & Agent Systems"),
    ("does he have experience with LLMs", "LLM & Agent Systems"),
    ("has he worked with LLMs", "LLM & Agent Systems"),
    ("does he know large language models", "LLM & Agent Systems"),
    ("does he know agents", "LLM & Agent Systems"),
    ("does he know ML", "ML & Modeling"),
    ("does he know machine learning", "ML & Modeling"),
    ("does he know backend", "Backend & ML Systems"),
    ("does he know adversarial testing", "Evaluation & Adversarial Testing"),
    ("does he know retrieval?", "Data & Retrieval"),
])
def test_does_he_know_reads_the_heading_of_a_skills_list(question, title):
    out = answer(question)
    assert out["mode"] == "extract"
    assert [s["title"] for s in out["sources"]] == [title]
    assert out["answer"].startswith(f"{title}: ")


@pytest.mark.parametrize("question", [
    "does he know systems", "does he know testing", "does he know agent", "does he know AWS",
])
def test_one_word_of_a_longer_heading_is_not_a_skill(question):
    assert answer(question)["mode"] == "fallback"


def test_does_he_know_a_tool_only_a_project_lists():
    out = answer("has he used LlamaIndex")
    assert [s["id"] for s in out["sources"]] == ["project/profile-rag/tags"]
    assert len(answer("has he used Mutation Testing")["sources"]) == 1  # the skills list wins
    assert len(answer("does he know Local-First")["sources"]) == 2


def test_does_he_know_python_keeps_its_prepared_answer():
    assert answer("does he know Python")["matched_question"].startswith("What programming lang")


# Other ways to ask about one skill. Unlike "does he know X", they also fit a job.
OTHER_SKILL_FORMS = [
    "has he ever used {}", "did he ever use {}", "can he use {}", "does he work with {}",
    "does he know how to use {}", "is he good at {}", "does he have {} experience",
    "does he have any {} experience", "{} experience", "experience with {}",
    "what is his experience with {}", "how much experience does he have with {}",
]


@pytest.mark.parametrize("form", OTHER_SKILL_FORMS)
def test_every_way_to_ask_about_a_skill_reads_the_lists(form):
    """ "Has he ever used AWS" quoted a line about a filter that missed an AWS key, and "does he
    know how to use Docker" found nothing."""
    import json
    import re

    from profile_rag.config import CORPUS
    from profile_rag.eval import unlisted_answered
    from profile_rag.retrieve import skill_items

    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    listed = [s for r in rows if r["section"] == "skills" for s in skill_items(r["text"])]
    assert len(listed) == 50
    assert [s for s in listed if not re.search(
        rf"(?<!\w){re.escape(s)}(?!\w)", answer(form.format(s))["answer"] or "", re.IGNORECASE
    )] == []
    unlisted = [q.removeprefix("does he know ") for q in unlisted_answered()[1]]
    assert [s for s in unlisted if answer(form.format(s))["mode"] != "fallback"] == []


@pytest.mark.parametrize("form", OTHER_SKILL_FORMS)
def test_every_way_to_ask_about_a_skill_reads_the_project_tags(form):
    """ "Does he know how to use ONNX" found nothing, though a project has the tag ONNX."""
    from profile_rag.retrieve import _passages, _skills_lists, _tags

    tags = {t for n in _passages() if n.node_id.endswith("/tags") for t in _tags(n.text)}
    only_a_tag = sorted(t for t in tags if not _skills_lists(t))
    assert "onnx" in only_a_tag and "python" not in only_a_tag
    assert [t for t in only_a_tag if answer(form.format(t))["mode"] == "fallback"] == []


def test_a_tool_only_a_project_lists_gets_the_same_tags_in_other_forms():
    for q in ("does he know how to use ONNX", "is he good at ONNX?"):
        assert answer(q) == answer("does he know ONNX"), q
    # A word that no list, tag, job or summary has still gets no answer.
    assert answer("healthcare experience")["mode"] == "fallback"


@pytest.mark.parametrize(("question", "source"), [
    ("has he ever used Tableau", "experience/Yashoda Hospitals/"),
    ("Tableau experience", "experience/Yashoda Hospitals/"),
    ("does he have hospital experience", "experience/Yashoda Hospitals/"),
    ("does he work with hospitals", "experience/Yashoda Hospitals/"),
    ("accounting experience", "experience/RB Associates/"),
    ("does he have medical imaging experience", "experience/USC"),
    ("does he have data science experience", "education/"),
    ("full stack experience", "project/ai-remixmate/overview"),
    ("experience with Agent Shield", "project/agent-shield/overview"),
])
def test_a_job_a_degree_or_a_project_summary_that_names_it_still_counts(question, source):
    assert answer(question)["sources"][0]["id"].startswith(source)


@pytest.mark.parametrize("question", [
    "does he have work experience", "does he have professional experience",
    "does he have any experience", "does he have relevant experience", "what is his experience",
    "summarize his experience", "work experience", "professional experience",
    "industry experience", "internship experience", "does he have internship experience",
    "does he have any internship experience?", "his previous experience",
    "What is his current job?",
    "recent experience", "most recent experience", "latest experience", "current experience",
    "job experience", "previous work experience", "past work experience", "prior work experience",
    "relevant work experience", "professional work experience", "full time experience",
    "career experience", "employment experience", "corporate experience", "company experience",
    "role experience", "practical experience", "technical experience", "experience in industry",
    "experience in the industry", "does he have experience in the industry?",
    "did he have any experience in the industry", "any relevant experience", "part-time experience",
    "experience in previous roles", "hands-on experience", "earlier experience",
    "Aditya's most recent professional work experience",
    "commercial experience", "industrial experience", "other experience", "additional experience",
])
def test_experience_without_a_skill_gets_the_work_history(question):
    assert answer(question).get("matched_question") == "Where has Aditya worked before?"


@pytest.mark.parametrize(("question", "source"), [
    ("company agents experience", "project/company-agents/tags"),
    ("is he good at work", "profile/identity"),
    ("technical writing experience", None),
    ("job search experience", None),
    ("software engineering experience", None),
])
def test_a_word_about_jobs_next_to_another_word_is_not_the_work_history(question, source):
    got = answer(question)["sources"]
    assert (got[0]["id"] if got else None) == source


def test_no_skill_or_project_name_is_read_as_a_word_about_jobs():
    import json

    from profile_rag.config import ROOT
    from profile_rag.retrieve import _JOB_WORDS, _passages, _tags, skill_items

    names = {n.metadata["title"].lower() for n in _passages() if n.node_id.startswith("project/")}
    for n in _passages():
        if n.metadata["section"] == "skills":
            names |= {s.lower() for s in (*skill_items(n.text), *n.metadata["title"].split(" & "))}
        elif n.node_id.endswith("/tags"):
            names |= set(_tags(n.text))
    rows = (ROOT / "eval" / "unlisted_skills.jsonl").read_text().splitlines()
    names |= {json.loads(x)["q"].removeprefix("does he know ").lower() for x in rows if x.strip()}
    assert len(names) > 100
    assert {name for name in names if set(name.replace("-", " ").split()) <= _JOB_WORDS} == set()


def test_a_skill_name_alone_quotes_the_skills_list_that_has_it():
    """ "Python" alone quoted a count of Python tests."""
    import json

    from profile_rag.config import CORPUS
    from profile_rag.retrieve import skill_items

    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    lists = {r["id"]: skill_items(r["text"]) for r in rows if r["section"] == "skills"}
    bad = {}
    for source, items in lists.items():
        for skill in items:
            got = answer(f"{skill}?")["sources"]
            if not got or got[0]["id"] != source:
                bad[skill] = got and got[0]["id"]
    assert bad == {}


@pytest.mark.parametrize(("question", "source"), [
    ("Tableau", "experience/Yashoda Hospitals/"),  # only a job names it, so it is still searched
    ("n8n", "project/sourcewarden/overview"),  # a project label, and its summary says more
    ("traderbot", "project/traderbot/overview"),
    ("Agent Shield", "project/agent-shield/overview"),
])
def test_another_name_alone_is_still_searched(question, source):
    assert answer(question)["sources"][0]["id"].startswith(source)


@pytest.mark.parametrize(("question", "matched"), [
    ("does he have vector database experience", "Which vector databases does Aditya know?"),
    ("does he have computer vision experience", "What computer vision work has Aditya done?"),
    ("what experience does he have with RAG",
     "What is Aditya's experience with RAG and retrieval?"),
    ("is he good at programming", "Who is Aditya Chunduri?"),
])
def test_other_ways_to_ask_keep_their_prepared_answer(question, matched):
    assert answer(question)["matched_question"] == matched


@pytest.mark.parametrize("question", [
    "is vitamin C good", "what does he know", "does he know how to lead a team",
])
def test_other_questions_are_not_read_as_does_he_know(question):
    from profile_rag.retrieve import _asked_skill, _plain

    assert _asked_skill(_plain(question)) is None


@pytest.mark.parametrize(("question", "project"), [
    ("what is agentshield", "agent-shield"),
    ("what is agent-shield", "agent-shield"),
    ("which voice synthesis does akashic tree use", "akashic-tree"),
    ("what is AI remix mate", "ai-remixmate"),
    ("does trader bot trade with real money", "traderbot"),
    ("what is freezegate", "freeze-gate"),
    ("what is Spectra Guard", "spectraguard"),
    ("what is source warden", "sourcewarden"),
    ("what is taint gate?", "taintgate"),
])
def test_another_spelling_of_a_project_name_finds_the_project(question, project):
    out = answer(question)
    assert out["mode"] != "fallback"
    assert out["sources"][0]["id"].startswith(f"project/{project}/")


def test_only_whole_project_names_are_respelled():
    from profile_rag.retrieve import _respell

    assert _respell("What is AgentShield?") == "What is Agent Shield?"
    for q in ("did the meta-learner actually speed up AutoML", "what is Agent Shield",
              "open source wardens", "my-agentshield-fork"):
        assert _respell(q) == q


def test_a_search_answer_lists_each_page_once():
    urls = [s["url"] for s in answer("does traderbot trade with real money")["sources"]]
    assert urls == ["https://chunduri-aditya.github.io/Portfolio/work/traderbot/"]
    for q in ("Tableau dashboards", "MLflow experiments", "retinal artery vein segmentation"):
        urls = [s["url"] for s in answer(q)["sources"]]
        assert len(urls) == len(set(urls)), q


def test_a_cut_inside_a_quote_is_shown():
    from profile_rag.retrieve import WHOLE_CHARS, extract

    filler = "is a sentence that is long enough to push the whole passage over the limit"
    sents = [f"{lead} {filler}." for lead in
             ("The first kiwi", "The second alpha", "The third kiwi", "The fourth kiwi",
              "The fifth omega")]
    text = " ".join(sents)
    assert len(text) > WHOLE_CHARS
    assert extract("kiwi", text) == f"{sents[0]} [...] {sents[2]} {sents[3]}"
    # Neighbours stay joined the way the site has them.
    assert extract("durian", text) == " ".join(sents[:3])


def test_two_skills_in_one_question_are_not_read_as_one_name():
    assert answer("does he know Python and SQL")["sources"][0]["section"] == "skills"
    # A passage of a project that names both tools may now come first; the skills list that
    # names them must still be among the sources.
    out = answer("does he know FastAPI and Flask")
    assert out["mode"] == "extract"
    assert "skills" in [s["section"] for s in out["sources"]]
    for q in ("does he know Java and Rust", "has he used Kafka, Spark", "has he used AWS or GCP"):
        assert answer(q)["mode"] == "fallback", q


def test_answer_text_questions_quote_the_corpus():
    """The score of these questions is reported by profile_rag.eval, with no floor: they were
    written by an agent after the code, so passing them proves little."""
    import json

    from profile_rag.config import CORPUS, ROOT
    from profile_rag.eval import answers_missing

    rows = [json.loads(x) for x in (ROOT / "eval" / "answers.jsonl").read_text().splitlines()]
    corpus = " ".join(json.loads(x)["text"] for x in CORPUS.read_text().splitlines() if x.strip())
    assert [r["must_say"] for r in rows if r["must_say"] not in corpus] == []
    missing, n = answers_missing()
    assert n == len(rows) == 24
    assert set(missing) <= {r["q"] for r in rows}
