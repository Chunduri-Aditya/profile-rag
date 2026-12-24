# profile-rag

Question answering over my [portfolio site](https://chunduri-aditya.github.io/Portfolio/), with no LLM in the answer path.

Ask a question and get a quoted or stored answer with a link to its source, or no answer. No text is generated.

**How:** BM25 and vector search fused by reciprocal rank, then a cross encoder reranker, on CPU.

**Result:** on 45 self written questions, a right passage is in the top three for 40 (recall@3 0.889). That is under my floor of 0.97, so one test fails. I kept the floor. An earlier set of 48 questions scored 0.979.

**State:** deployed on Render, with a cold start delay. It answers from an exported copy of the site text, which can be older than the site.

```bash
uv sync
uv run python -m profile_rag.build          # index corpus/portfolio.jsonl into data/
uv run python -m profile_rag.ask "where did Aditya study"
```

## How it works

A question close to one of the 20 in `faq.yaml` (cosine 0.88 or more) gets that stored answer.
Every other question goes to the search.

The corpus is the portfolio's own `content.ts`, exported as fact sized chunks by
`npm run export:corpus` in the Portfolio repo. Retrieval is BM25 plus a dense index
(Chroma, `BAAI/bge-small-en-v1.5` via fastembed) fused by reciprocal rank, reranked by a
cross encoder (`Xenova/ms-marco-MiniLM-L-6-v2`), then the best one to three sentences of
the top chunk are returned with links back to the site. If the reranker scores the top chunk
under a fixed floor, there is no answer. Everything runs on CPU with ONNX models, and no API
key is needed.

## Run the API

After `uv sync` and the build above:

```bash
uv run uvicorn profile_rag.api:app --reload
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
uv run pytest                               # builds the index first; the recall floor test fails today, see below
uv run python -m profile_rag.eval           # recall@1/3 and MRR per retrieval mode
```

The eval bank in `eval/questions.jsonl` holds 45 self written questions. `tests/test_retrieval.py`
sets a recall@3 floor of 0.97 for hybrid search plus rerank. The current score is 0.889 (40 of 45),
so `test_eval_floor` fails. The other 20 tests pass. The floor stays where it is. An earlier set of
48 questions scored 0.979. The bank is relabelled when the site text changes. The scores rate the
search, not the text of the answers.

## API

- `GET /health` returns the chunk count and the sha256 of the corpus file, so you can check which export a deployment serves.
- `GET /suggestions` returns the FAQ questions.
- `POST /ask {"question"}` returns `{answer, mode: faq|extract|fallback, score, sources[], latency_ms}`.
  A fallback has a null answer and a `suggestions` list. Questions are capped at 500 characters, and `/ask` at
  30 requests a minute per IP. CORS allows the portfolio origin and localhost.

## Deploy

`Dockerfile` builds the index, warms the model caches into the image and listens on port 8000. The service is
deployed on Render. The portfolio reads the URL from `VITE_PROFILE_CHAT_URL` at build time.

## How this was built

Built with AI coding agents as a supporting tool. The architecture, the thinking and the planning are mine.
