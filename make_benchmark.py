"""Generate reproducible synthetic vectors for index timing, not TV relevance."""

from pathlib import Path

import numpy as np


def unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32")


def main():
    rng = np.random.default_rng(42)
    vectors = unit(rng.normal(size=(10000, 384)).astype("float32"))
    queries = unit(rng.normal(size=(100, 384)).astype("float32"))
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)
    np.savez_compressed(data_dir / "index_benchmark.npz", vectors=vectors, queries=queries)
    print("Created 10000 vectors and 100 independent queries; dimension 384, seed 42")


if __name__ == "__main__":
    main()
