import hashlib
import json
import os

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_SIZE = 384
CACHE_DIR = "cache"
VECTORS_FILE = "embeddings.npy"
META_FILE = "embeddings.json"


def embedding_text(show):
    """Combine genres and description into the text that represents a show."""
    genres = (show.get("genres") or "").strip()
    description = show["description"].strip()
    return f"Genres: {genres}. {description}" if genres else description


def load_model():
    """Load the embedding model on the CPU. Imported here so startup stays fast."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_ID, device="cpu")


def encode_shows(model, shows):
    """Return (vectors, ids): a float32 (n, 384) array of unit vectors and the IDs in row order."""
    texts = [embedding_text(show) for show in shows]
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    ids = [show["id"] for show in shows]
    return np.asarray(vectors, dtype=np.float32), ids

def catalogue_hash(shows):
    """SHA-256 of the ordered IDs and embedding texts. Stable between runs, unlike hash()."""
    pairs = [[show["id"], embedding_text(show)] for show in shows]
    text = json.dumps(pairs, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_cache(vectors, ids, shows, cache_dir=CACHE_DIR):
    """Write the vectors, then the metadata that marks them as valid."""
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, VECTORS_FILE), vectors)
    meta = {"model_id": MODEL_ID, "catalogue_hash": catalogue_hash(shows), "ids": ids}
    with open(os.path.join(cache_dir, META_FILE), "w", encoding="utf-8") as f:
        json.dump(meta, f)


def load_cache(shows, cache_dir=CACHE_DIR):
    """Return (status, vectors, ids). status is "loaded", "missing" or "invalid"."""
    vectors_path = os.path.join(cache_dir, VECTORS_FILE)
    meta_path = os.path.join(cache_dir, META_FILE)
    if not os.path.exists(vectors_path) and not os.path.exists(meta_path):
        return "missing", None, None

    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        vectors = np.load(vectors_path, allow_pickle=False)
    except (OSError, ValueError):
        return "invalid", None, None

    expected_ids = [show["id"] for show in shows]
    valid = (
        isinstance(meta, dict)
        and meta.get("model_id") == MODEL_ID
        and meta.get("catalogue_hash") == catalogue_hash(shows)
        and meta.get("ids") == expected_ids
        and vectors.dtype == np.float32
        and vectors.shape == (len(shows), EMBEDDING_SIZE)
        and bool(np.isfinite(vectors).all())
    )
    if not valid:
        return "invalid", None, None
    return "loaded", vectors, expected_ids

def search_vector(vectors, ids, favourite_ids):
    """Average the favourites' vectors and normalize the result to length 1."""
    row_of = {show_id: row for row, show_id in enumerate(ids)}
    favourite_vectors = vectors[[row_of[show_id] for show_id in favourite_ids]]
    average = favourite_vectors.mean(axis=0)
    length = np.linalg.norm(average)
    if not np.isfinite(length) or length == 0:
        raise ValueError("the average favourite vector has zero length")
    return (average / length).astype(np.float32)


def recommend_numpy(vectors, ids, query, favourite_ids, k=5):
    """Return the top k (id, score) pairs by dot product, excluding favourites.

    Equal scores are ordered by show ID so results are repeatable.
    """
    scores = vectors @ query
    excluded = set(favourite_ids)
    order = sorted(range(len(ids)), key=lambda row: (-scores[row], ids[row]))
    results = []
    for row in order:
        if ids[row] in excluded:
            continue
        results.append((ids[row], float(scores[row])))
        if len(results) == k:
            break
    return results

def build_faiss_index(vectors):
    """Build an HNSW inner-product index over the float32 unit vectors."""
    import faiss

    index = faiss.IndexHNSWFlat(EMBEDDING_SIZE, 16, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = 64
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def recommend_faiss(index, ids, query, favourite_ids, k=5):
    """Return up to k (id, score) pairs from FAISS, excluding favourites."""
    scores, rows = index.search(query.reshape(1, -1), k + len(favourite_ids))
    excluded = set(favourite_ids)
    results = []
    seen = set()
    for score, row in zip(scores[0], rows[0]):
        if row < 0:  # FAISS returns -1 when it finds fewer neighbours than requested.
            continue
        show_id = ids[row]
        if show_id in excluded or show_id in seen:
            continue
        seen.add(show_id)
        results.append((show_id, float(score)))
        if len(results) == k:
            break
    return results

if __name__ == "__main__":
    # Development check for Step 4.
    from main import load_shows

    shows = load_shows()
    model = load_model()

    one = model.encode(embedding_text(shows[0]))
    print("One embedding shape:", one.shape)

    vectors, ids = encode_shows(model, shows)
    print("All embeddings shape:", vectors.shape, vectors.dtype)
    print("First IDs:", ids[:3])
    norms = np.linalg.norm(vectors, axis=1)
    print(f"Vector lengths: min={norms.min():.4f} max={norms.max():.4f}")