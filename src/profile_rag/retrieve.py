"""Answer path with no LLM: FAQ match -> hybrid retrieval -> cross-encoder rerank
-> sentence extraction. Everything runs on CPU with ONNX models."""
import os
import re
from functools import lru_cache

import chromadb
import numpy as np
import yaml
from fastembed.rerank.cross_encoder import TextCrossEncoder
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore

from . import config
from .build import load_nodes

CANDIDATES = 6           # fused candidates handed to the reranker
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# One ONNX thread per session. Free hosts grant a fraction of a core, and the
# default thread-per-core sessions thrash under that quota (55 to 153 s per
# answer at 0.1 CPU, measured 2026-09-22).
ONNX_THREADS = int(os.getenv("PROFILE_RAG_ONNX_THREADS", "1"))
FAQ_THRESHOLD = 0.88     # cosine between query and FAQ question embeddings
# Cross-encoder logit below which we do not answer. "Does he know <a listed skill>" often
# scores -4 to -7; all but two of the questions in eval/unanswerable.jsonl score under -8.
ANSWER_FLOOR = -7.5
MAX_SENTENCES = 3
WHOLE_CHARS = 450        # a passage this short is quoted whole; cutting it only loses facts
CUT = " [...] "          # stands where a quote leaves sentences out
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


@lru_cache(maxsize=1)
def _embed() -> FastEmbedEmbedding:
    # A placeholder LLM object: nothing calls it, and a bare None makes
    # LlamaIndex print "Using MockLLM" on every process start.
    Settings.llm = MockLLM()
    Settings.embed_model = FastEmbedEmbedding(model_name=config.EMBED_MODEL, threads=ONNX_THREADS)
    return Settings.embed_model


@lru_cache(maxsize=1)
def _retrievers():
    _embed()
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    store = ChromaVectorStore(chroma_collection=client.get_or_create_collection(config.COLLECTION))
    index = VectorStoreIndex.from_vector_store(store)
    dense = index.as_retriever(similarity_top_k=CANDIDATES)
    bm25 = BM25Retriever.from_persist_dir(str(config.BM25_DIR))
    bm25.similarity_top_k = CANDIDATES
    hybrid = QueryFusionRetriever(
        [dense, bm25], similarity_top_k=CANDIDATES, num_queries=1,
        mode="reciprocal_rerank", use_async=False, llm=Settings.llm,
    )
    return {"dense": dense, "bm25": bm25, "hybrid": hybrid}


@lru_cache(maxsize=1)
def _reranker() -> TextCrossEncoder:
    return TextCrossEncoder(model_name=RERANK_MODEL, threads=ONNX_THREADS)


def candidates(question: str, mode: str = "hybrid") -> list[NodeWithScore]:
    return _retrievers()[mode].retrieve(question)


_NAME = re.compile(r"\b(?:Aditya(?: Chunduri)?|Chunduri)(['’]s)?(?![\w-])", re.IGNORECASE)
_FILLER = frozenset("who tell me about".split())


def _name_to_pronoun(question: str) -> str:
    return _NAME.sub(lambda m: "his" if m[1] else "he", question)


def _drop_name(question: str) -> str:
    """Every chunk is about Aditya, so his name says nothing about which one answers.

    Left in, it lifts the bio over the answer floor for any question that names him
    ("how old is Aditya"). It stays when he is all the question asks about.
    """
    out = _name_to_pronoun(question)
    return out if _terms(out) - _FILLER else question


def _in_context(n: NodeWithScore) -> str:
    """The chunk as the reranker reads it: whose it is and which page it is from.

    A chunk like "Evidence: 132 test functions" names no project, and a skills or
    education chunk does not say whose it is. The about page speaks for itself.
    """
    section, title = n.node.metadata["section"], n.node.metadata["title"]
    whose = "" if section == "about" else f"Aditya's {section}: "
    return f"{whose}{title}. {n.node.get_content()}"


def rerank(question: str, nodes: list[NodeWithScore]) -> list[NodeWithScore]:
    if not nodes:
        return []
    scores = list(_reranker().rerank(_drop_name(question), [_in_context(n) for n in nodes]))
    out = [NodeWithScore(node=n.node, score=float(s)) for n, s in zip(nodes, scores)]
    out.sort(key=lambda n: (-n.score, n.node.node_id))
    return out


_STOP = frozenset(
    "a an the of to in on for and or is are was were be it its this that he his what how "
    "which does did do with by at as from has have".split()
)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9.+#/-]*")


def _terms(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP}


def extract(question: str, text: str) -> str:
    """Keep the sentences that share the most terms with the question.

    Lexical on purpose: a second cross-encoder pass over every sentence of a
    long chunk cost 12 s at 0.1 CPU. Ties keep the earlier sentence, so the
    chunk's own lead survives when the question matches nothing specific.
    """
    sents = [s.strip() for s in _SENT.split(text) if s.strip()]
    if len(sents) <= MAX_SENTENCES or len(text) <= WHOLE_CHARS:
        return text.strip()
    q = _terms(question)
    scored = sorted(range(len(sents)), key=lambda i: (-len(q & _terms(sents[i])), i))
    keep = sorted(scored[:MAX_SENTENCES])
    out = sents[keep[0]]
    for prev, i in zip(keep, keep[1:]):
        out += (" " if i == prev + 1 else CUT) + sents[i]
    return out


@lru_cache(maxsize=1)
def _faq():
    """The FAQ entries, then one row per phrasing: its entry and its embedding."""
    entries = yaml.safe_load((config.ROOT / "faq.yaml").read_text())
    rows = [(e, phrase) for e in entries for phrase in (e["q"], *e.get("also", ()))]
    vecs = np.array(_embed().get_text_embedding_batch([phrase for _, phrase in rows]))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return entries, [e for e, _ in rows], vecs


# Visitors ask "is he open to work"; the FAQ questions say "Aditya". FAQ lookup only:
# in the search step the extra name pulls in every chunk that mentions him.
_PRONOUN = re.compile(r"\b(he|him|his)\b", re.IGNORECASE)


def _name_pronouns(question: str) -> str:
    return _PRONOUN.sub(
        lambda m: "Aditya's" if m[0].lower() == "his" else "Aditya", question
    )


def faq_match(question: str) -> dict | None:
    _, owners, vecs = _faq()
    q = np.array(_embed().get_query_embedding(_name_pronouns(question)))
    q /= np.linalg.norm(q)
    sims = vecs @ q
    i = int(sims.argmax())
    return {**owners[i], "score": float(sims[i])} if sims[i] >= FAQ_THRESHOLD else None


@lru_cache(maxsize=1)
def _store() -> ChromaVectorStore:
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return ChromaVectorStore(chroma_collection=client.get_or_create_collection(config.COLLECTION))


def _node_by_id(node_id: str):
    """Exact lookup in the persisted index, so an FAQ source never depends on top-k."""
    found = _store().get_nodes(node_ids=[node_id])
    return found[0] if found else None


def indexed_count() -> int:
    """How many chunks the built index holds, whatever the corpus file says."""
    return _store().client.count()


def _source(n: NodeWithScore) -> dict:
    return {"id": n.node.node_id, "score": n.score, "text": n.node.get_content(), **n.node.metadata}


def _one_per_page(sources: list[dict]) -> list[dict]:
    """The first source of each link, in order."""
    first: dict[str, dict] = {}
    for s in sources:
        first.setdefault(s["url"], s)
    return list(first.values())


def suggestions() -> list[str]:
    return [e["q"] for e in _faq()[0]]


def warm() -> dict:
    """Load the embedder, both indexes, the FAQ table and the reranker.

    An FAQ hit never touches the reranker, so warming through answer() left
    the cross-encoder to load (or download) on the first real question.
    """
    _faq()
    nodes = candidates("warm up query", mode="hybrid")
    ranked = rerank("warm up query", nodes)
    return {"chunks": len(nodes), "reranked": len(ranked)}


def skill_items(text: str) -> list[str]:
    """ "Data & Retrieval: SQL, SQLite" -> ["SQL", "SQLite"]; "C (coursework)" -> "C"."""
    return [s.split(" (")[0].strip() for s in text.split(": ", 1)[1].split(",")]


def _names(thing: str, text: str) -> bool:
    """Whole words only: "Java" is not named by "JavaScript", nor "C" by "C++"."""
    return bool(re.search(rf"(?<!\w){re.escape(thing)}(?![\w+#])", text, re.IGNORECASE))


def _lists_it(question: str, n: NodeWithScore) -> bool:
    """True for a skills passage that lists, word for word, something the question names."""
    return n.node.metadata["section"] == "skills" and any(
        _names(s, question) for s in skill_items(n.node.get_content())
    )


# "agentshield" found nothing though the site says "Agent Shield". Known spellings only: no
# guessing at typos.
_SPELLINGS = {
    "agentshield": "Agent Shield",
    "agent-shield": "Agent Shield",
    "akashic tree": "AkashicTree",
    "remix mate": "RemixMate",
    "trader bot": "traderbot",
    "freezegate": "Freeze Gate",
    "spectra guard": "SpectraGuard",
    "source warden": "Sourcewarden",
    "taint gate": "taintgate",
}
_SPELLED = re.compile(rf"(?<![\w-])(?:{'|'.join(_SPELLINGS)})(?![\w-])", re.IGNORECASE)


def _respell(question: str) -> str:
    return _SPELLED.sub(lambda m: _SPELLINGS[m[0].lower()], question)


def _plain(question: str) -> str:
    """One fixed form for exact matching: "List Aditya's skills." -> "list his skills"."""
    return " ".join(_name_to_pronoun(question).lower().split()).rstrip("?.! ")


@lru_cache(maxsize=1)
def _passages() -> list[TextNode]:
    """Every passage in the site's own order, for exact lookups that must not depend on search."""
    return load_nodes()


def _tags(text: str) -> list[str]:
    """ "Tags: Python, OWASP / MITRE ATLAS." -> python, owasp, mitre atlas.

    Exports before 2026-12-24 ended with ". Status: SHIPPED."; without it the last tag kept the
    full stop, so "does he know Local-First" found no project.
    """
    tags = text.removeprefix("Tags: ").split(". Status: ")[0].rstrip(". ")
    return re.split(", | / ", tags.lower())


# A bare word has too little meaning for the search: "background" found a project. "What does he
# do" has only words that the search skips. Each one goes to the prepared answer (its "q" in
# faq.yaml), or to no answer where the site has none.
_ONE_WORD = {
    **dict.fromkeys(["email", "contact", "contact info", "linkedin", "github"],
                    "How can I contact Aditya?"),
    **dict.fromkeys(["education", "degree", "school", "college"], "Where did Aditya study?"),
    **dict.fromkeys(["experience", "work", "job", "jobs", "current job",
                     "what is his current job", "internship", "internships"],
                    "Where has Aditya worked before?"),
    **dict.fromkeys(["publications", "papers"], "What are Aditya's publications?"),
    "location": "Where is Aditya based?",
    **dict.fromkeys(["background", "about", "bio", "who is he", "what does he do",
                     "what does he do for a living", "what is his job"], "Who is Aditya Chunduri?"),
    **dict.fromkeys(["resume", "cv", "help"], None),
}
# "Previous work experience" or "experience in the industry": no word names a skill, so it asks for
# the work history. Any other word ("hospital experience") names something to look up.
_JOB_WORDS = frozenset(
    "a an any at did have he his in the experience "
    "actual additional career commercial companies company corporate current earlier employment "
    "former full hands industrial industry internship internships job jobs last latest most on "
    "other overall part past practical previous prior professional real recent related relevant "
    "role roles technical time total work workplace world".split()
)


# A question asks for a whole list when it names projects, skills or what he built, and has no
# word outside these two sets. Any other word may narrow it down ("projects at USC", "soft
# skills"), and then the whole list would be a wrong answer.
_LIST_WORDS = frozenset(
    "a about all any are bring build built can completed could create created describe develop "
    "developed did do does done else far for give has have he he's his in is kind kinds list made "
    "make me name names of on other past please portfolio previous project projects see set show "
    "site skill skills skillset so some sort sorts tech technical tell the there thing things to "
    "was were what what's whats which work worked working you "
    "one two three four five ten 1 2 3 4 5 10".split()
)
_RANK_WORDS = frozenset(
    "best biggest cool favorite favourite important impressive interesting key last latest main "
    "major most newest notable recent recently significant strongest top".split()
)
# Whole questions: as a plain word, "where" would let "where did he build his projects" through.
_LIST_PHRASES = ("show me his work", "where are his projects", "where can i see his projects")


def _asked_list(plain: str) -> str | None:
    """The site section whose whole list the question asks for: "project", "skills" or none."""
    # "Most" ranks them whatever word follows: "most complex project", "most useful skills".
    plain = re.sub(r"\bmost \w+(?= (?:project|skill))", "most", plain.replace("’", "'"))
    if plain in _LIST_PHRASES:
        return "project"
    words = set(plain.replace("how many ", "what ").replace(",", " ").split())
    if words - _LIST_WORDS - _RANK_WORDS:
        return None
    projects = words & {"project", "projects"}
    if words & {"skill", "skills", "skillset"}:
        return None if projects else "skills"
    # "What has he built", not "can he build things" or "what are you made of".
    what_he_built = (
        re.search(r"\b(?:what|what's|whats|things) (?!are you)", plain)
        and words & {"he", "he's", "you"}
        and words & {"build", "built", "create", "created", "develop", "developed", "made"}
    )
    return "project" if projects or what_he_built else None


_PROJECTS_USING = re.compile(
    "(?:which|what)(?: of his)? projects? "
    "(?:use[sd]?|(?:has he built|did he build) (?:with|using)) (.+)"
)


def _tagged(tool: str, n: TextNode) -> bool:
    """A project tag is the tool or starts with it: "Llama" finds "Llama 3.1 8B" and "TypeScript"
    finds "React/TypeScript", but "AI" does not find "Inspect AI"."""
    starts = re.compile(re.escape(_SKILL_ALIASES.get(tool, tool)) + r"(?![\w+#])")
    return n.node_id.endswith("/tags") and any(
        starts.match(part) for tag in _tags(n.text) for part in (tag, *tag.split("/"))
    )


def _list_answer(plain: str) -> dict | None:
    """Every project title or skills passage, word for word, for a question that asks for the list.

    Search returns one passage, so "list his projects" got one unrelated project.
    """
    if using := _PROJECTS_USING.fullmatch(plain):
        nodes = [n for n in _passages() if _tagged(using[1], n)]
        if not nodes and " " not in using[1]:
            # One word is the name of a tool. The search would quote any line that has it:
            # for AWS, one about a filter that missed an AWS key.
            return _no_answer()
    elif section := _asked_list(plain):
        nodes = [n for n in _passages() if n.metadata["section"] == section
                 and (section == "skills" or n.node_id.endswith("/overview"))]
    else:
        return None
    if not nodes:
        return None
    ranked = not using and _RANK_WORDS & set(plain.split())
    first_line = ["The site does not rank them."] if ranked else []
    lines = [n.text if n.metadata["section"] == "skills" else n.metadata["title"] for n in nodes]
    return {
        "answer": "\n".join(first_line + lines),
        "mode": "extract",
        "score": 1.0,  # an exact lookup, not a ranking
        "items": [{"title": n.metadata["title"], "url": n.metadata["url"]} for n in nodes],
        "sources": _one_per_page([_source(NodeWithScore(node=n, score=1.0)) for n in nodes]),
    }


_DOES_HE_KNOW = re.compile(
    "(?:(?:does|did) he (?:know|use|have (?:any )?experience (?:with|in))"
    "|has he (?:used|worked with)|is he familiar with) (?:the )?(.+?)(?: before)?"
)
# Other ways to ask about one skill. They also fit a job ("hospital experience"), so when no skills
# list names it, a job, a degree, a publication or the summary of a project may answer before the
# project tags do.
_OTHER_FORMS = re.compile(
    "(?:(?:has|did|does|can) he ever (?:used?|work(?:ed)? with)|can he (?:use|work with)"
    "|(?:does|did) he work with|does he know how to use"
    "|is he (?:good|skilled|experienced|proficient) (?:at|in|with)"
    "|(?:(?:what|how much|any|his|what is his) )?experience (?:does he have )?(?:with|in|using)"
    ") (?:the )?(.+?)(?: before)?"
    "|(?:(?:does|did) he have )?(?:any )?(.+) experience"
)
_SKILL_ALIASES = {
    "bash": "bash scripts",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    **dict.fromkeys(["llms", "language models", "large language models"], "llm"),
    **dict.fromkeys(["agents", "ai agents"], "agent systems"),
    "machine learning": "ml",
    "backend development": "backend",
}


def _asked_skill(plain: str, form: re.Pattern = _DOES_HE_KNOW) -> str | None:
    """ "has he used c++ before" -> "c++". Two skills, or more than three words, is no one name."""
    m = form.fullmatch(plain)
    skill = m and next(filter(None, m.groups()))
    if not skill or len(skill.split()) > 3 or re.search(",| and | or ", skill):
        return None
    return skill


def _asked_otherwise(plain: str) -> str | None:
    """ "aws experience" -> "aws". "What is his experience" names no skill."""
    skill = _asked_skill(plain, _OTHER_FORMS)
    return None if not skill or _STOP & set(skill.split()) else skill


def _skills_lists(skill: str) -> list[TextNode]:
    """The skills lists that name it, in an item or as one side of their heading ("LLM & Agent
    Systems")."""
    skill = _SKILL_ALIASES.get(skill, skill)

    def listed(n: TextNode) -> bool:
        names = [s.lower() for s in skill_items(n.text) + n.metadata["title"].split(" & ")]
        return skill in names or any(skill in s.split("/") for s in names)

    return [n for n in _passages() if n.metadata["section"] == "skills" and listed(n)]


def _skill_answer(skill: str) -> dict:
    """Quote the skills list that names it, else the project tags that do, else no answer.

    Never a search: a passage that only mentions the word proves nothing, and "does he know
    AWS" was answered with a line about a filter that missed an AWS key.
    """
    tag = _SKILL_ALIASES.get(skill, skill)
    found = _skills_lists(skill) or [
        n for n in _passages() if n.node_id.endswith("/tags") and tag in _tags(n.text)
    ]
    return _quote_first(found) if found else _no_answer()


def _quote_first(found: list[TextNode]) -> dict:
    return {"answer": found[0].text, "mode": "extract", "score": 1.0,
            "sources": [_source(NodeWithScore(node=n, score=1.0)) for n in found[:3]]}


def _says_he_did(skill: str, n: NodeWithScore) -> bool:
    """True for a job, a degree, a publication or what a project is, if it names the skill. A
    detail inside a project proves nothing: the only line with AWS is about a filter that missed
    an AWS key."""
    if n.node.metadata["section"] == "project" and not n.node_id.endswith(("/overview", "/tags")):
        return False
    text = f"{n.node.metadata['title']} {n.node.get_content()}".replace("-", " ")
    skill = skill.replace("-", " ")
    return _names(skill, text) or _names(f"{skill}s", text)


def _no_answer(score: float | None = None) -> dict:
    return {"answer": None, "mode": "fallback", "score": score,
            "sources": [], "suggestions": suggestions()}


def _prepared(entry: dict, score: float) -> dict:
    nodes = [_node_by_id(i) for i in (entry["source"], *entry.get("more_sources", ()))]
    sources = [_source(NodeWithScore(node=n, score=score)) for n in nodes if n]
    return {"answer": entry["a"], "mode": "faq", "matched_question": entry["q"],
            "score": score, "sources": sources}


def answer(question: str) -> dict:
    question = _respell(question)
    plain = _plain(question)
    word = re.sub("^(?:his|does he have(?: any)?) ", "", plain)
    words = set(re.split("[ -]", word))
    if "experience" in words and words <= _JOB_WORDS:
        word = "experience"
    if word in _ONE_WORD:
        entry = next((e for e in _faq()[0] if e["q"] == _ONE_WORD[word]), None)
        return _prepared(entry, 1.0) if entry else _no_answer()
    if not _terms(question):  # "?" or "the": nothing to look up, and search would return noise
        return _no_answer()
    if listed := _list_answer(plain):
        return listed
    skill, other = _asked_skill(plain), _asked_otherwise(plain)
    hit = faq_match(question)
    if hit and (not (skill or other) or _names(skill or other, f"{hit['q']} {hit['a']}")):
        return _prepared(hit, hit["score"])
    if skill:
        return _skill_answer(skill)
    if lists := _skills_lists(other or plain):  # or the name alone, "Python"
        return _quote_first(lists)
    if hit:  # "does he have professional experience": no skill, and close to a prepared question
        return _prepared(hit, hit["score"])
    nodes = candidates(question, mode="hybrid")
    ranked = rerank(question, [n for n in nodes if not other or _says_he_did(other, n)])
    best = ranked[0].score if ranked else None
    if ranked and best < ANSWER_FLOOR:
        # The reranker scores bare lists low: "does he know SQL" read as no answer.
        ranked = [n for n in ranked if _lists_it(question, n)]
    if not ranked:  # the search reads six passages, so a tool that only a tag names can be missed
        return _skill_answer(other) if other else _no_answer(best)
    top = ranked[0]
    return {
        "answer": extract(question, top.node.get_content()),
        "mode": "extract",
        "score": top.score,
        "sources": _one_per_page([_source(n) for n in ranked[:3]]),
    }
