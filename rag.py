import os, glob
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def load_docs(folder="docs"):
    docs = []
    for path in glob.glob(os.path.join(folder, "*")):
        name = os.path.basename(path)
        if path.endswith((".txt", ".md")):
            docs.append((name, open(path, encoding="utf-8").read()))
        elif path.endswith(".pdf"):
            text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
            docs.append((name, text))
    return docs

def chunk_text(text, size=500, overlap=100):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), step) if words[i:i + size]]

class RAG:
    def __init__(self, folder="docs", chunk_size=500, overlap=100):
        self.chunks, self.sources = [], []
        for name, text in load_docs(folder):
            for c in chunk_text(text, chunk_size, overlap):
                self.chunks.append(c)
                self.sources.append(name)
        if not self.chunks:
            raise ValueError("No documents found in docs/")
        emb = get_model().encode(self.chunks, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def retrieve(self, query, k=4):
        q = get_model().encode([query], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(q, k)
        return [(self.chunks[i], self.sources[i], float(s)) for i, s in zip(ids[0], scores[0])]

    def answer(self, query, k=4):
          hits = self.retrieve(query, k)
          context = "\n\n".join(f"[{n+1}] ({src}) {txt}" for n, (txt, src, _) in enumerate(hits))
          prompt = (
            "Answer the question using ONLY the context below. Cite sources like [1], [2]. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}"
          )
          from google import genai
          client = genai.Client()  # reads GEMINI_API_KEY from the environment
          resp = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
            contents=prompt,
          )
          return resp.text, hits
