"""Grounded Q&A: answer questions from your own documents, with sources.

Pipeline: load docs -> chunk -> embed -> retrieve top-k -> answer from passages.
If nothing relevant is retrieved, it says so instead of guessing.
"""
import argparse
import glob
import os
import re

import numpy as np

DOCS_DIR = "docs"
CHUNK_WORDS = 50      # words per chunk
OVERLAP_WORDS = 10    # words shared between neighbouring chunks
TOP_K = 3
MIN_SCORE = 0.25      # below this, we treat the question as "not in the documents"
NOT_FOUND = "I couldn't find that in the documents."


# 1. LOAD + CHUNK -------------------------------------------------------------
def load_chunks(folder=DOCS_DIR):
    chunks = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        words = open(path, encoding="utf-8").read().split()
        step = CHUNK_WORDS - OVERLAP_WORDS
        for i, start in enumerate(range(0, len(words), step)):
            piece = words[start:start + CHUNK_WORDS]
            if piece:
                chunks.append({"source": os.path.basename(path), "id": i,
                               "text": " ".join(piece)})
            if start + CHUNK_WORDS >= len(words):
                break
    return chunks


# 2. EMBED --------------------------------------------------------------------
def tokenize(text):
    """Lowercase words with crude suffix stripping so 'reimbursed' ~ 'reimbursement'."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in ENGLISH_STOP_WORDS:
            continue
        for suf in ("ement", "ments", "ment", "ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


class Embedder:
    """kind='tfidf' (default, no downloads) or 'st' (sentence-transformers)."""

    def __init__(self, kind, texts):
        self.kind = kind
        if kind == "st":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                                         stop_words=None, ngram_range=(1, 1))
            self.model.fit(texts)

    def encode(self, texts):
        if self.kind == "st":
            vecs = self.model.encode(texts, normalize_embeddings=True)
        else:
            vecs = self.model.transform(texts).toarray()
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.where(norms == 0, 1, norms)
        return np.asarray(vecs)


# 3. RETRIEVE -----------------------------------------------------------------
def retrieve(question, chunks, embedder, matrix, k=TOP_K):
    q = embedder.encode([question])[0]
    scores = matrix @ q                      # cosine similarity (vectors normalised)
    best = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in best]


# 4. ANSWER -------------------------------------------------------------------
def answer(question, hits, use_llm=True):
    if not hits or hits[0][1] < MIN_SCORE:
        return NOT_FOUND
    if use_llm and os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        context = "\n\n".join(f"[{c['source']}] {c['text']}" for c, _ in hits)
        resp = anthropic.Anthropic().messages.create(
            model=os.getenv("MODEL", "claude-sonnet-4-5"),
            max_tokens=400,
            system=("Answer ONLY using the passages provided. Cite the source file "
                    "in brackets, e.g. [leave_policy.txt]. If the passages do not "
                    f"contain the answer, reply exactly: {NOT_FOUND}"),
            messages=[{"role": "user",
                       "content": f"Passages:\n{context}\n\nQuestion: {question}"}],
        )
        return resp.content[0].text
    top, _ = hits[0]  # no LLM: return the best passage itself, with its source
    return f"{top['text']}  [{top['source']}]"


def ask(question, chunks, embedder, matrix, use_llm=True):
    hits = retrieve(question, chunks, embedder, matrix)
    print(f"\nQ: {question}")
    print(f"A: {answer(question, hits, use_llm)}")
    if hits and hits[0][1] >= MIN_SCORE:
        print("\nRetrieved passages:")
        for c, s in hits:
            if s >= MIN_SCORE:
                print(f"  - [{c['source']} #{c['id']}] (score {s:.2f}) {c['text'][:110]}...")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", help="omit for interactive mode")
    p.add_argument("--embedder", choices=["tfidf", "st"], default="tfidf")
    p.add_argument("--no-llm", action="store_true", help="skip the LLM, show best passage")
    p.add_argument("--docs", default=DOCS_DIR)
    a = p.parse_args()

    chunks = load_chunks(a.docs)
    if not chunks:
        raise SystemExit(f"No .txt files found in '{a.docs}'")
    emb = Embedder(a.embedder, [c["text"] for c in chunks])
    matrix = emb.encode([c["text"] for c in chunks])
    print(f"Indexed {len(chunks)} chunks from {a.docs}/ using '{a.embedder}'")

    if a.question:
        ask(a.question, chunks, emb, matrix, not a.no_llm)
    else:
        while (q := input("\nAsk a question (blank to quit): ").strip()):
            ask(q, chunks, emb, matrix, not a.no_llm)
