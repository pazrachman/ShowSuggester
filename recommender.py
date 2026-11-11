import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_SIZE = 384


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