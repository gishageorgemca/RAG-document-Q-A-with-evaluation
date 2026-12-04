# Document Q&A Assistant (RAG)

Ask questions over your own documents and get answers with cited sources.

## Architecture
docs/ -> chunking (sliding window) -> MiniLM embeddings -> FAISS index -> top-k retrieval -> Claude answer with citations -> Gradio UI

## Run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key
# put .txt/.md/.pdf files in docs/
python app.py
```

## Evaluate
Fill `eval.json` with 15-30 questions, then `python eval.py`.

| Chunk size | Overlap | hit@4 | MRR |
|---|---|---|---|
| 200 | 40 | ? | ? |
| 500 | 100 | ? | ? |
| 800 | 150 | ? | ? |

## Docker
```bash
docker build -t rag-app . && docker run -p 7860:7860 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY rag-app
```

## Limitations / next steps
- Keyword-based eval is approximate; add LLM-judged faithfulness
- Add hybrid search (BM25 + embeddings) and a reranker
- Add logging, latency tracking, and CI
