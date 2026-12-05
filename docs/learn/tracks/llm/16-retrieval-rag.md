# L16 · Retrieval and RAG

> **Goal:** know how to give a model the right information at the right time. Cover embedding search with cosine similarity, keyword search with BM25, chunking, hybrid retrieval and reranking, how to measure retrieval (recall@k, MRR), and how retrieval-augmented generation (RAG) fits together.

## 1. Why retrieval

A model's weights hold a blurred, frozen snapshot of its training data. It doesn't know your private documents or yesterday's news, and recall from weights can be wrong. **Retrieval-augmented generation (RAG)** finds relevant text at question time and puts it into the prompt, so the model answers from evidence it can quote.

```
question → retrieve top-k chunks from an index → prompt = instructions + chunks + question → answer with citations
```

## 2. Embedding (dense) search

An **embedding model** maps text to a vector such that texts with similar meaning have high cosine similarity (L01, L08). Index time: split the documents into chunks, embed each, store the vectors. Query time: embed the query and return the k chunks with the highest cosine similarity.

- With normalised vectors, cosine similarity equals the dot product, so search is a matrix–vector product.
- Exact search over millions of vectors is fast enough on a GPU; for billions, **approximate nearest-neighbour** indexes (graph-based HNSW, inverted-file with product quantisation) trade a little recall for big speedups.
- Dense search is good at paraphrase ("car" ~ "automobile") and weak at exact rare terms: part numbers, names, error codes.

<!-- viz L16 -->

## 3. Keyword (sparse) search: BM25

BM25 scores a document d for query terms t:

$$\text{score}(d) = \sum_{t\in q} \text{idf}(t)\,\frac{f(t,d)\,(k_1+1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)}$$

with $\text{idf}(t) = \ln\!\left(\frac{N - n_t + 0.5}{n_t + 0.5} + 1\right)$, where N is the number of documents and n_t the number containing t.

- **idf:** rare terms count more ("the" is worthless; "Kalman" is gold).
- **Saturation (k₁ ≈ 1.2–2):** the tenth occurrence of a word adds much less than the first.
- **Length normalisation (b ≈ 0.75):** long documents don't win just by containing more words.

BM25 is fast, needs no training and nails exact matches, which makes it a strong baseline that dense search doesn't always beat.

<!-- viz L16/2 -->

## 4. Hybrid search and reranking

- **Hybrid:** run both and merge the ranked lists. **Reciprocal rank fusion** scores each document Σ 1/(60 + rankᵢ) over the lists: simple and robust, with no score calibration needed.
- **Reranking:** take the top 50–100 candidates and rescore each (query, chunk) pair with a **cross-encoder**, a model that reads both together. It is much more accurate than comparing separate embeddings, and too slow to run over the whole corpus, so it's applied only to the shortlist.

## 5. Chunking

Documents are split into chunks small enough to embed precisely and to fit several into the prompt, but large enough to carry meaning.

- Typical sizes: 200–1,000 tokens, with **overlap** (10–20%) so a sentence cut at a boundary appears whole in one chunk.
- Prefer natural boundaries: headings, paragraphs, functions in code.
- Attach metadata (title, section, date, source) for filtering and citations; prepending the document title or a short summary to each chunk helps retrieval.

<!-- viz L16/1 -->

## 6. Measuring retrieval

Build a small labelled set of (question, relevant chunks) pairs and measure:

- **recall@k:** the fraction of relevant chunks found in the top k. If the evidence isn't retrieved, the generator can't use it;
- **MRR (mean reciprocal rank):** the average of 1/rank of the first relevant result;
- **nDCG:** rewards putting the most relevant results highest.

Then evaluate end to end: is the answer correct, and **faithful** (supported by the retrieved chunks rather than invented)?

## 7. Long context vs retrieval

Context windows now reach hundreds of thousands of tokens, so why retrieve? Cost and latency grow with prompt length; models use information in the middle of a very long context less reliably ("lost in the middle"); and corpora can be far bigger than any window. Retrieval and long context are complements: retrieve generously, then let the model read.

## 8. Agentic retrieval

Instead of a single retrieval step, an agent can decide when to search, reformulate queries, open documents and search again: retrieval as a tool (Agents track). This handles multi-hop questions ("Which company acquired the startup founded by X?") that one search can't answer.

## Check yourself

1. Unit vectors q = (0.6, 0.8), d₁ = (1, 0), d₂ = (0, 1). Which document ranks first?
   <details><summary>Answer</summary>cos(q, d₁) = 0.6, cos(q, d₂) = 0.8, so d₂ ranks first.</details>
2. N = 1,000 documents; a term appears in 10. What is its BM25 idf?
   <details><summary>Answer</summary>ln((1000 − 10 + 0.5)/(10 + 0.5) + 1) = ln(95.33) ≈ 4.557.</details>
3. Relevant documents for three queries are found at ranks 1, 3 and not at all (in the top 10). What are MRR@10 and recall@10?
   <details><summary>Answer</summary>MRR = (1 + 1/3 + 0)/3 = 0.444. Recall@10 = 2/3 (one relevant doc per query).</details>

## Practical

`docs/learn/tracks/llm/exercises/ex16_retrieval.py`: implement cosine top-k, BM25, reciprocal rank fusion, chunking with overlap, recall@k and MRR, and compare dense and keyword search on a tiny corpus.

```bash
uv run python docs/learn/tracks/llm/exercises/ex16_retrieval.py
```
