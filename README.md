# profile-rag

Question answering over my [portfolio site](https://chunduri-aditya.github.io/Portfolio/), with no LLM in the answer path.

Ask a question and get a quoted or stored answer with a link to its source, or no answer. No text is generated.

## In plain words

**What it is.** A question box for one person's portfolio website. You type "where did he work" and get a short answer, with a link to the page it came from.

**Why it exists.** Picture a recruiter with a few minutes and a site full of long project pages. They want to know one thing: has this person used PyTorch, a common tool for building AI models? Reading every page takes too long. A chatbot is quick, but the language model behind it (a program that writes new text) can state things that are not true. About someone's work history, that is worse than no answer.

**How it helps.** This tool searches the site's own text and copies out the best sentences, so you can check every answer at its source. Common questions get an answer prepared ahead of time from the same text. In the terminal, a prepared answer starts with the question it was written for, so you can see when that is not quite what you asked. Ask for "his projects" or "his skills" and you get the whole list, with a link for each. When it finds nothing close enough, the tool says it has no answer. In a check with 111 questions the site cannot answer, 108 got "no answer" and 3 got an unrelated one. The demo page lists that and its other limits.

Demo page with real output: [docs/showcase/index.html](docs/showcase/index.html)

```bash
./scripts/demo.sh
```

## In short, for engineers

**How:** exact lookups for lists and "does he know X", stored answers for common questions, and for the rest BM25 and vector search fused by reciprocal rank, then a cross encoder reranker, on CPU.

**Result:** on 43 self written questions, a right passage is in the top three for 37. That is a recall@3 of 0.860 (recall@3 is how often a right passage is among the first three). It is under my floor of 0.97, so that test fails, and three more tests fail since the copy of the site text was refreshed on 2026-12-30 (see "Check"). I kept the floor. On the site text of 2026-11-20 the score was 0.933 (42 of 45 questions). An earlier set of 48 questions scored 0.979. That older score comes from my earlier notes and is not reproduced in this repo.

**State:** deployed on Render, with a cold start delay. It answers from an exported copy of the site text, which can be older than the site. The copy in this repo was exported on 2026-12-30 and has 528 passages; the deployed service has it only after the next deploy.

```bash
uv sync
uv run python -m profile_rag.build          # index corpus/portfolio.jsonl into data/
uv run python -m profile_rag.ask "where did Aditya study"
```

## How it works

A question goes through these steps in order and stops at the first one that settles it:

1. **Spelling:** known other spellings of eight project names are rewritten to the site's own
   (`agentshield` to `Agent Shield`). There is no typo correction.
2. **One word:** a short fixed table sends words like `education`, `job` or `papers`, and a few short
   questions like `what does he do`, to a stored answer. `resume` and `cv` get no answer, because the site
   text holds none. `help` gets the example questions. A question about his experience made only of plain words
   about jobs, like `previous work experience` or `experience in the industry`, gets the stored work history
   ([58-experience-questions.txt](docs/showcase/evidence/58-experience-questions.txt)).
3. **Nothing to look up** (`?`, `the`): no answer.
4. **Lists:** a question that names his projects, his skills or what he built gets every project title or
   skills list, word for word, if each of its other words is on a fixed list of plain words. `list his projects` and
   `name his other projects` do; `what projects did he do at USC` does not. For "best", "main" or
   "most impressive" the list starts with the line "The site does not rank them." "Which projects use X" reads the
   project tags. A one word X that no tag names, such as AWS, gets no answer.
5. **Stored answer:** a question close to one of the 23 in `faq.yaml`, or to another phrasing listed there
   under `also` (cosine 0.88 or more), gets that answer, with the matched question. For "does he know X",
   the stored answer must name X.
6. **One skill.** For "does he know X", "has he used X" and a few like them, X is looked up in the skills
   lists and their headings, then in the project tags. If neither names it, there is no answer. A tag has to
   match in full: "does he know Llama" gets no answer, because the tag is "Llama 3.1 8B". These forms
   never search, so "has he used Tableau", a tool named only in a job text, gets no answer.
   Other forms ("has he ever used X", "can he use X", "is he good at X", "X experience") and the name of a
   skill alone look in the same skills lists first. If no list names X, they go on to a close stored answer
   and then to the search. For the other forms the search leaves out the details inside a project and quotes
   a passage only if it names X; if none does, X is looked up in the project tags. So "Tableau experience" gets
   a job, "does he know how to use ONNX" gets the tags of a project, and "AWS experience" gets no answer.
7. **Search**, as described next.

Steps 2, 4 and 6 read the whole question and know a fixed set of words. A question with another word goes on
to steps 5 and 7, so "what projects is he currently working on" gets one unrelated passage. So does "AWS"
alone, because nothing marks it as a skill
([62-everyday-questions.txt](docs/showcase/evidence/62-everyday-questions.txt)). "Work history", "last job",
"current role" and "previous jobs" also get an unrelated passage (the same file). 62 wordings with
the answers of three versions on the site text of 2026-11-20, eight of them not good then:
[42-wordings-before-after.txt](docs/showcase/evidence/42-wordings-before-after.txt).

The corpus is the portfolio's own `content.ts`, exported as fact sized chunks by
`npm run export:corpus` in the Portfolio repo. Retrieval is BM25 plus a dense index
(Chroma, `BAAI/bge-small-en-v1.5` via fastembed) fused by reciprocal rank, reranked by a
cross encoder (`Xenova/ms-marco-MiniLM-L-6-v2`), then the best one to three sentences of
the top chunk are returned with links back to the site; a chunk of up to 450 characters is returned
whole. Where a quote skips sentences in between, it shows `[...]`; a cut at the end of a passage is not marked. If the reranker scores the top chunk
under a fixed floor, there is no answer, unless a skills list among the candidates names the thing asked about. Everything runs on CPU with ONNX models, and
no API key is needed.

The reranker does not see his name in the question, because every chunk is about him and the name
matched the bio whatever was asked. The vector search is exhaustive, so an answer does not change
between restarts.

## Run the API

After `uv sync` and the build above:

```bash
uv run uvicorn profile_rag.api:app --reload     # then open http://127.0.0.1:8000/ and type a question
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"what is Agent Shield"}'
```

## Model cache

The two ONNX models download on first use. By default fastembed caches them in the system temp folder (`fastembed_cache` under `tempfile.gettempdir()`), and the OS can purge that folder. Set `FASTEMBED_CACHE_PATH` to a durable folder before `build`, `pytest` and `uvicorn`:

```bash
export FASTEMBED_CACHE_PATH="$HOME/.cache/fastembed"
```

The Docker image sets it to `/app/.fastembed`.

## Ask from the terminal

```bash
uv run python -m profile_rag.ask "what is Agent Shield"
uv run python -m profile_rag.ask --mode dense "retinal segmentation"   # raw vector search, no FAQ or rerank
```

## Check

```bash
uv run pytest                               # builds the index first; four tests fail today, see below
uv run python -m profile_rag.eval           # recall@1/3 and MRR per mode, false answers, listed and unlisted skills
uv run python scripts/bench.py              # start and answer times on this computer
```

The eval bank in `eval/questions.jsonl` holds 43 self written questions. `tests/test_retrieval.py`
sets a recall@3 floor of 0.97 for hybrid search plus rerank. The current score is 0.860 (37 of 43),
so `test_eval_floor` fails. Three more tests fail since the copy of the site text was refreshed on
2026-12-30. Of the 16 held out questions, 13 get a right passage first, under their floor of 14
(`test_holdout_top_answer_floor`). "How many tests does traderbot have" quotes a passage about deny and
allow tests, not the one with the count (`test_reranker_sees_which_project_a_chunk_belongs_to`). "How does
twin handle privacy of transcripts" gets no answer (`test_transcript_privacy_question_is_answered`). The
other 380 tests pass. The floors and the expectations stay where they are. The bank is relabelled
when the site text changes: on 2026-12-30 the passage ids were moved to where their text now stands, and two
questions were retired because the site no longer states their answer. The scores rate the search, not the
text of the answers ([63-eval.txt](docs/showcase/evidence/63-eval.txt),
[64-tests.txt](docs/showcase/evidence/64-tests.txt)).

Three more checks run the whole answer path. Of the 111 questions in `eval/unanswerable.jsonl`, which the
site cannot answer, 3 get an answer. Asked "does he know X" for each of the 50 skills the site lists,
the answer names all 50. Asked the same for the 22 skills in `eval/unlisted_skills.jsonl`, which no skills
list or project tag names, it answers none. Eleven other ways to ask give the same two counts, and the 57
names only a project tag has get an answer in all twelve forms. Tests check both on the present site text;
[57-skill-questions.txt](docs/showcase/evidence/57-skill-questions.txt) shows the output on the text of
2026-11-20, which had 52 skills and 53 such names. These are exact lookups, so they show
that the lookup works, not that the search got better. The answer floor was chosen with most of the 111 questions in view.

One more check rates the text shown. Each of the 24 questions in `eval/answers.jsonl` names words the answer must
contain, copied from the corpus, and 20 answers do. These questions were written after the code, so this is not
an independent score. Of the four misses, two say the right thing in other words. The other two quote a nearby
fact: "what F1 score does racket-vision reach" gets the score of the baseline it was compared with.

`.github/workflows/tests.yml` runs ruff and all tests except the recall floor on every push. The floor test runs
in its own step, "recall floor (known failing)", so its result stays visible without failing the run. The
three tests that fail since 2026-12-30 are in the main step, so that step fails until they are settled. The
workflow has not run yet; it starts with the first push. `tests/test_showcase.py` fails when the demo page or
the counts in this file stop matching the saved output and the data files.

## API

- `GET /` returns a small web page to type a question into. It is one file, `src/profile_rag/static/index.html`, and loads nothing from other sites.
- `GET /health` returns `chunks` (passages in the corpus file), `indexed` (passages in the built index) and the sha256 of the corpus file, so you can check which export a deployment serves. `ok` is false when the two counts differ. The status code is 200 either way.
- `GET /suggestions` returns the FAQ questions.
- `POST /ask {"question"}` returns `{answer, mode: faq|extract|fallback, score, sources[], latency_ms}`.
  A `faq` answer also has `matched_question`. A list answer (`mode: extract`) also has
  `items: [{title, url}]`, one for each of the last lines of `answer`. `score` is 1.0 when the answer came from
  an exact lookup (steps 2, 4 and 6 above); otherwise it is the cosine for `faq` and the reranker score for
  `extract`. List and search answers name each link once in `sources`. A prepared answer names every passage
  that states part of it (`source`, then `more_sources` in `faq.yaml`), so a link can repeat. A fallback has a null answer and a `suggestions` list. Questions are capped at 500 characters, and `/ask` at
  30 requests a minute per IP. CORS allows the portfolio origin and localhost.

## Deploy

`Dockerfile` builds the index, warms the model caches into the image and listens on port 8000. The server runs
as a user without root rights, and starting it installs nothing. The current file has not been built yet. The service is
deployed on Render. The portfolio reads the URL from `VITE_PROFILE_CHAT_URL` at build time.

Behind a proxy, all visitors may share one rate limit, because the service sees only the proxy's address. Set
`PROFILE_RAG_TRUSTED_PROXY_HOPS` to the number of proxies in front of it (default 0) to count each visitor by
`X-Forwarded-For`. A number that is too high lets a visitor fake their address, so check the host's value first.

## What is left to do

These steps need a decision, an account, or a normal terminal:

1. **Read what is shown word for word before it goes live:** the prepared answers in `faq.yaml` (three are new:
   where he has worked, PyTorch, vector databases), the extra phrasings under `also`, and the sentence
   "The site does not rank them." (shown for words such as "best", "main", "recent" or "most impressive"). Seven
   prepared answers were rewritten on 2026-12-30 from the refreshed site text, so read these first: Easley Dunn,
   Persona RAG, who he is, AI RemixMate, AI Health Journal, MetaLearnML and Sourcewarden. Three answers state
   something the passages they link to do not (the MIT License of Agent Shield, the second preprint, and "AI" in
   "AI coding agent" for taintgate). They are
   listed in `NOT_IN_THE_SOURCES` in `tests/test_retrieval.py`. Add them to the site text or change the answers.
2. **Decide on the answer key.** The search misses six of the 43 questions. Two of them still call Persona RAG by its old name, "twin", which is now the name of another project on the site, so the search looks there: "how does twin handle privacy of transcripts" and "how many chunks reach the model per turn in twin". Two more, "is he open to work" and "what are his publications", get their prepared answer on the live path, which this score skips. The last two are "which voice synthesis does AkashicTree use" and "does he know PyTorch". Renaming the two questions, or accepting other passages as right, changes the key, so it is left open. The earlier note on the key, for the text of 2026-11-20: [15-answer-key-question.txt](docs/showcase/evidence/15-answer-key-question.txt).
3. **Decide about tools named only in job texts.** "Has he used Tableau" gets no answer, although the site's
   text about his hospital internship names Tableau. "Has he ever used Tableau" and "Tableau experience" do quote
   that job. Adding such tools to the skills list on the site would fix it, or the first form could follow the
   rule of the others (`_asked_otherwise` in `retrieve.py`).
   Before and after: [21-everyday-before-after.txt](docs/showcase/evidence/21-everyday-before-after.txt).
4. **Update the site's entry about this tool.** The copy of the site text was refreshed on 2026-12-30 from the Portfolio repo (commit `aaed957`, 528 passages). It still lacks one publication, and the site's entry about this tool gives the score of an older commit. After the next change to the site: export again, copy the file, rebuild, relabel the bank and rerun the tests.
5. **Check what was not checked here:** the web page and service on a real port, the Docker build, the first download of the two search models, and the demo page in a browser and on a phone.

   ```bash
   uv run uvicorn profile_rag.api:app --port 8017      # then open http://127.0.0.1:8017/
   docker build -t profile-rag:check . && docker run --rm -p 8000:8000 profile-rag:check
   ```

6. **Merge, push and deploy.** The public service does not have these changes yet.
7. **Set `PROFILE_RAG_TRUSTED_PROXY_HOPS` on the host,** once you know how many proxies stand in front of the service. See "Deploy".
8. **Make the site show the new fields:** `matched_question` (which prepared question was answered) and `items` (a link for each line of a list). A prepared answer can now have several `sources`, so check how the site shows them.
9. **Set up an uptime check** on `/health`. The deployed service has a cold start delay.
10. **Try a larger reranker** on a normal terminal. It was not downloaded here. Example: `Xenova/ms-marco-MiniLM-L-12-v2` as `RERANK_MODEL` in `retrieve.py`.

## How this was built

Built with AI coding agents as a supporting tool. The architecture, the thinking and the planning are mine.
