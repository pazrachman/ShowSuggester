<div align="center">

# 📺 ShowSuggester

**Pick up to three TV shows you love. Get five you'll probably love next, and one that doesn't exist yet.**

A terminal recommender for a catalogue of 2,000 real TV shows. It uses sentence embeddings, exact NumPy search, a FAISS HNSW index, and an LLM that invents a new show from your taste.

![Python](https://img.shields.io/badge/python-3.12-blue)
![Embeddings](https://img.shields.io/badge/embeddings-all--MiniLM--L6--v2-orange)
![FAISS](https://img.shields.io/badge/index-FAISS%20HNSW-0467DF)
![LLM](https://img.shields.io/badge/LLM-OpenRouter-6E56CF)
![Tests](https://img.shields.io/badge/pytest-18%20tests-brightgreen)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64)

</div>

---

## What it does

```
ShowSuggester Remix
Loaded 2000 shows.

1. Choose favourites
2. Recommend with NumPy and FAISS
3. Invent a show
4. Exit
```

| | Feature | How it works |
|---|---|---|
| ✅ | **Checks the catalogue on start** | Show IDs must be unique and every show must have a description. |
| 🔎 | **Find your favourites** | Type a show ID or a title. Exact titles match first, otherwise [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) suggests the 3 closest. Shows that share a title stay apart by ID, year and language. |
| 🧠 | **Recommend by meaning** | Each show becomes a 384-dimensional vector of its genres and description. Your favourites are averaged into one query vector, and the 5 closest shows are returned. |
| ⚖️ | **Two engines, side by side** | The same query runs through exact NumPy search and an approximate FAISS HNSW index, so you can compare the two lists. |
| 💾 | **Cached embeddings** | Vectors are saved to disk with a SHA-256 of the catalogue and the model name. The cache is reused only if nothing changed, and rebuilt otherwise. |
| ✨ | **Invent a show** | An LLM (`google/gemini-2.5-flash-lite` via OpenRouter, up to 512 tokens) reads your favourites and an optional theme, and pitches an original, fictional show: title, genre and a 100–150 word pitch. The client is created only when you choose this option, so everything else works without a key. |
| ⏱️ | **Benchmark** | NumPy versus FAISS HNSW on 10,000 synthetic vectors: build time, query time and Recall@10. |

## How recommendations work

```mermaid
flowchart LR
    C[(shows.csv<br/>2,000 shows)] --> T["genres + description"]
    T --> E[all-MiniLM-L6-v2]
    E --> V[(unit vectors<br/>2000 × 384)]
    V --> K{{disk cache<br/>SHA-256 checked}}
    F[Your 1–3 favourites] --> A[average + normalize]
    V --> A
    A --> Q[query vector]
    Q --> N[NumPy<br/>exact dot product]
    Q --> H[FAISS HNSW<br/>approximate]
    N --> R[Top 5, favourites excluded]
    H --> R
```

- **Similarity** is the dot product of unit vectors (cosine similarity). It ranks shows, but it is **not a probability**.
- **Ties** are broken by show ID, so NumPy results are repeatable.
- **Favourites are never recommended back** to you.

## Quick start

**Requirements:** Python 3.12. An [OpenRouter](https://openrouter.ai) key is needed only for *Invent a show*.

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/pazrachman/ShowSuggester.git
cd ShowSuggester
uv sync
cp .env.example .env        # add OPENROUTER_API_KEY to use "Invent a show"
uv run --env-file .env python main.py
```

Or with pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first recommendation downloads the embedding model and encodes all 2,000 shows. Later runs load the cached vectors from `cache/`.

> **Note:** `faiss-cpu` is pinned below 1.16 because 1.16 ships wheels for macOS 15 only. The API is the same.

## Example session

A typo still finds the show, and duplicate titles stay apart:

```
Show ID or title: Breaking Bda
Suggested shows:
tvmaze-169 | Breaking Bad | 2008 | English
...
Show ID or title: The Office
Matching shows:
tvmaze-526   | The Office | ...
tvmaze-1292  | The Office | ...
tvmaze-69044 | The Office | ...
```

RapidFuzz's `WRatio` also rates partial matches highly (`King` appears among the suggestions for *Breaking Bda*, because "king" is inside "breaking"), so the program never picks for you: you choose an ID from the list.

Recommendations for **Breaking Bad**, from the cached embeddings:

1. **Complications** (similarity 0.6077)
2. Ozark
3. Мажор
4. Oz
5. Heroes

NumPy and FAISS returned the same five shows. The top pick has nothing to do with drugs, but its description is about an ordinary man compromising his morals, which is Walter White's arc. The embeddings matched a theme, not keywords.

## Benchmark

```bash
python make_benchmark.py    # 10,000 random unit vectors + 100 queries, seed 42
python benchmark.py
```

It compares exact NumPy search with FAISS HNSW (`efSearch` 16 and 64) on one CPU thread, with a warm-up before timing.

| Method | Build (s) | Mean query (ms) | Recall@10 |
|---|---|---|---|
| NumPy (exact) | — | 0.1565 | 1.000 |
| FAISS HNSW, efSearch=16 | 1.324 | 0.0410 | 0.168 |
| FAISS HNSW, efSearch=64 | 1.324 | 0.0779 | 0.433 |

**What this shows:**

- FAISS answers about 4× faster (efSearch=16) or 2× faster (efSearch=64), but finds only 2 to 4 of the true 10 nearest neighbours.
- The low recall comes from the data: random vectors in 384 dimensions are almost orthogonal, so every distance looks alike and the graph has no neighbourhoods to follow. On the real show embeddings, which do have structure, FAISS returned the same top 5 as NumPy.
- Building the index took 1.3 s. Saving about 0.1 ms per query, it pays off only after roughly 11,500 queries. For a 2,000-show catalogue, plain NumPy is the better choice.

## Tests and lint

```bash
uv run --env-file .env pytest
uv run --env-file .env ruff check .
```

18 tests, with no network and no model download: a fake embedding model and a fake LLM client stand in for the real ones. They cover:

- the query vector, dot-product scores, tie order and excluding favourites, in both NumPy and FAISS
- favourite selection: blank, unknown and duplicate input, the 3-show limit, done and cancel
- title search with duplicate titles
- the embedding cache: reused when unchanged, rejected after a catalogue change, missing
- the show generator: answer text, empty answers and a missing API key

The cache test replaces model loading with a function that raises, so the test fails if the program ever re-encodes when a valid cache exists.

## Project layout

```
ShowSuggester/
├── main.py              # menu, catalogue loading, favourite selection, output
├── recommender.py       # embeddings, cache, query vector, NumPy and FAISS search
├── generator.py         # "Invent a show" prompt and OpenRouter call
├── benchmark.py         # NumPy vs FAISS HNSW timing and Recall@10
├── make_benchmark.py    # reproducible synthetic benchmark data
├── test_recommender.py  # unit tests with fakes, no network
├── course_models.json   # model IDs used by the app
└── shows.csv            # 2,000-show catalogue (TVmaze, CC BY-SA 4.0)
```

## Tech stack

Python 3.12 · NumPy · sentence-transformers (`all-MiniLM-L6-v2`) · FAISS (HNSW) · RapidFuzz · OpenAI SDK via OpenRouter · pytest · Ruff · uv

## Data and license

Show data comes from **[TVmaze](https://www.tvmaze.com)** and its contributors, under [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It is a fixed snapshot from 27 October 2026, with HTML removed and fields flattened into CSV. See [`DATA_SOURCE.txt`](DATA_SOURCE.txt) for the full notice and column descriptions. The license covers the dataset, not the Python code.

---

