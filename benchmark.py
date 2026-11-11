import time

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

BENCHMARK_PATH = "data/index_benchmark.npz"
K = 10
WARMUP_QUERIES = 10
EF_SEARCH_VALUES = (16, 64)


def numpy_top_k(vectors, query, k=K):
    """Exact top k rows by inner product, highest score first."""
    scores = vectors @ query
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


def build_index(vectors):
    """Build the HNSW index and return it with the build time in seconds."""
    start = time.perf_counter()
    index = faiss.IndexHNSWFlat(vectors.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.add(vectors)
    return index, time.perf_counter() - start


def time_queries(search, queries):
    """Warm up on the first queries, then time all queries one at a time.

    Returns (mean milliseconds per query, list of result row arrays).
    """
    for query in queries[:WARMUP_QUERIES]:
        search(query)

    results = []
    start = time.perf_counter()
    for query in queries:
        results.append(search(query))
    elapsed = time.perf_counter() - start
    return elapsed / len(queries) * 1000, results


def recall_at_k(found, reference, k=K):
    """Average share of the exact top k that the approximate search found."""
    shares = [len(set(f.tolist()) & set(r.tolist())) / k for f, r in zip(found, reference)]
    return sum(shares) / len(shares)


def main():
    data = np.load(BENCHMARK_PATH)
    vectors = np.ascontiguousarray(data["vectors"], dtype=np.float32)
    queries = np.ascontiguousarray(data["queries"], dtype=np.float32)
    print(
        f"Benchmark: {len(vectors)} vectors, {len(queries)} queries, "
        "CPU, one numerical thread."
    )

    faiss.omp_set_num_threads(1)
    rows = []
    with threadpool_limits(limits=1):
        print("Building benchmark index...")
        index, build_seconds = build_index(vectors)

        print("NumPy: Running warm-up and timed queries...")
        numpy_ms, reference = time_queries(lambda q: numpy_top_k(vectors, q), queries)
        rows.append(("NumPy", None, numpy_ms, 1.0))

        for ef_search in EF_SEARCH_VALUES:
            name = f"FAISS HNSW efSearch={ef_search}"
            print(f"{name}: Running warm-up and timed queries...")
            index.hnsw.efSearch = ef_search
            faiss_ms, found = time_queries(
                lambda q: index.search(q.reshape(1, -1), K)[1][0], queries
            )
            # Recall is calculated after timing, outside the timed section.
            rows.append((name, build_seconds, faiss_ms, recall_at_k(found, reference)))

    print()
    print("Method | Build seconds | Mean query milliseconds | Recall@10")
    for name, build, ms, recall in rows:
        build_text = "N/A" if build is None else f"{build:.3f}"
        print(f"{name} | {build_text} | {ms:.4f} | {recall:.3f}")
    print("Benchmark finished")


if __name__ == "__main__":
    main()