# Grounded Q&A (RAG)

Answers questions from your own documents instead of the model's memory, shows the passages it used, and says so honestly when the answer isn't there.

## How it works
1. **Chunk**: each `.txt` file in `docs/` is split into 50-word chunks with 10 words of overlap.
2. **Embed**: chunks and questions become vectors. Default is TF-IDF (light stemming, no downloads). `--embedder st` uses sentence-transformers (`all-MiniLM-L6-v2`).
3. **Retrieve**: cosine similarity picks the top 3 chunks, and the passages are printed with source file, chunk number and score.
4. **Answer**: if an `ANTHROPIC_API_KEY` is set, the LLM answers using only those passages and cites the source file. Without a key (or with `--no-llm`), the best passage is returned with its source.
5. **Honesty**: if the best score is below `MIN_SCORE` (0.25), it replies "I couldn't find that in the documents." and never guesses.

## Run
```
pip install -r requirements.txt
python rag.py "How many days of annual leave do I get?" --no-llm
python rag.py "Who won the cricket world cup?" --no-llm     # -> not in the documents
python rag.py                                               # interactive mode
export ANTHROPIC_API_KEY=your_key                           # optional: LLM-written answers with citations
```
Add your own `.txt` files to `docs/` to query them.

## Decisions
- TF-IDF by default so a reviewer can run it instantly with no model download or API key. Semantic embeddings are one flag away.
- A similarity threshold, plus a strict prompt when an LLM is used, gives the "not in the documents" behaviour.
- The threshold is tuned for the sample docs. For other documents, adjust `MIN_SCORE`.
