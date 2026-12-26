# FinBase Customer Support Assistant

A RAG assistant that answers questions from six FinBase policy documents, cites the section and page, and says so when the answer is not there.

## Architecture

```mermaid
flowchart LR
  A[6 PDFs] --> B[Parse and clean] --> C[Section chunks] --> D[bge-small embeddings] --> E[(FAISS)]
  Q[Question] --> R[Rewrite follow-up] --> H[FAISS + BM25, rank fusion]
  E --> H --> L[Gemini] --> S[Answer with sources]
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # add your Gemini API key
python -m app.rag             # build the index
uvicorn app.main:app --reload
```

Open http://localhost:8000. API docs are at `/docs`.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | required |
| `GEMINI_MODEL` | main model |
| `GEMINI_FALLBACK_MODEL` | used when the main model is busy, rate limited or times out |

## API

`POST /api/chat` with `{"question": "...", "history": [{"role": "user", "content": "..."}]}` returns `answer`, `grounded` and `sources`.

## Design choices

- **Section-aware chunks** of about 900 characters, so citations come from real headings. Table rows are rebuilt from word positions.
- **Deduplication:** repeated FAQs are kept once. Section numbers inside FAQs are removed because some point to the wrong section.
- **Hybrid search:** vectors handle paraphrases, BM25 handles exact terms such as card names and error codes.
- **Hallucination control:** the model must mark whether the context answers the question and which chunks it used. Citations are built from stored metadata, never from model text.
- **No similarity threshold:** near-miss questions (home loan vs personal loan) score high, so a cutoff does not separate them reliably.

## Evaluation

```bash
python eval/evaluate.py             # hit@5 and MRR: vector, BM25, hybrid
python eval/evaluate.py --answers   # answer, citation and abstention checks
pytest
```

The answer check looks for key values in the reply (and abstention for unsupported questions). It does not measure groundedness, so answers were also read by hand.

### Results

Retrieval on 23 answerable questions:

| Mode | hit@5 | MRR |
|---|---|---|
| Vector | 1.00 | 0.98 |
| BM25 | 1.00 | 0.91 |
| Hybrid | 1.00 | 0.98 |

Answers: 27/27 passed, including 4 unsupported questions that were correctly refused. Most or all of these answers came from the fallback model, `gemini-3.5-flash-lite`, because `gemini-3.8-flash` kept returning 429, 503 or 504.

Hybrid search did not beat vector-only on this set. Every mode reaching 1.00 also suggests the questions are too easy to separate them. Retrieval is measured with 5 chunks, while the app sends 8 to the model.

### Conflicts found in the data

- Metal card forex markup: Section 1.3 says 1.00%, the Section 21 fee schedule says 1.00% + GST.
- Luxe fee waiver: the policy says preceding membership year, an FAQ says previous calendar year. The assistant mentions both.
- Some FAQs quote the wrong section number, so citations come from the real section headings.

## Deployment

Live URL: https://finbase-support-assistant-uk91.onrender.com

The index and embedding model are built into the Docker image, so restarts do not lose them.

```bash
docker build -t finbase .
docker run --env-file .env -p 7860:7860 finbase
```

## Limitations

- History lives in the browser only.
- The parser relies on the `Section N:` heading style of these files.
- The evaluation set is small and written close to the document wording.
- Free model quotas can cause slow or failed replies.