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
| `GEMINI_MODEL` | optional model override |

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

The answer check looks for key values in the reply. Groundedness still needs a manual read.

### Results

Add your measured results here.

## Deployment

Use any Docker host. The index is built into the image, so restarts do not lose it.

## Limitations

- History lives in the browser only.
- The parser relies on the `Section N:` heading style of these files.
- The evaluation set is small.
