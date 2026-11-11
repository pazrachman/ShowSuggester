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