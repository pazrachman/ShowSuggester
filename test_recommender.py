import types

import numpy as np
import pytest

import generator
import main
import recommender

# ---------- Helpers ----------

def make_show(show_id, title, description="A test description.", genres="Drama"):
    return {
        "id": show_id,
        "title": title,
        "description": description,
        "genres": genres,
        "premiered": "2020-01-01",
        "language": "English",
    }


SHOWS = [
    make_show("tvmaze-1", "Alpha"),
    make_show("tvmaze-2", "Beta"),
    make_show("tvmaze-3", "Gamma"),
    make_show("tvmaze-4", "Delta"),
]
SHOWS_BY_ID = {show["id"]: show for show in SHOWS}


def feed_input(monkeypatch, answers):
    """Replace input() with a fixed list of answers."""
    answers = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))


def unit_rows(count, seed=0):
    """Random float32 unit vectors with the real embedding size."""
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, recommender.EMBEDDING_SIZE)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class FakeModel:
    """Stands in for SentenceTransformer: no download needed."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return unit_rows(len(texts))


def fake_client(content, calls):
    """Object shaped like the OpenAI client that returns fixed text."""

    def create(**kwargs):
        calls.append(kwargs)
        message = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    completions = types.SimpleNamespace(create=create)
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))


# ---------- Similarity with small vectors ----------

IDS = ["a", "b", "c"]
VECTORS = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)


def test_search_vector_is_normalized_average():
    query = recommender.search_vector(VECTORS, IDS, ["a", "b"])
    assert np.allclose(query, [2**-0.5, 2**-0.5])


def test_numpy_scores_are_dot_products():
    query = recommender.search_vector(VECTORS, IDS, ["a"])
    results = recommender.recommend_numpy(VECTORS, IDS, query, ["a"], k=2)
    assert [show_id for show_id, _ in results] == ["c", "b"]
    assert results[0][1] == pytest.approx(0.6)
    assert results[1][1] == pytest.approx(0.0)


def test_equal_scores_are_ordered_by_id():
    vectors = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32)
    ids = ["a", "z", "m"]
    query = np.array([0.6, 0.8], dtype=np.float32)
    results = recommender.recommend_numpy(vectors, ids, query, ["a"], k=2)
    assert [show_id for show_id, _ in results] == ["m", "z"]


def test_zero_average_vector_raises():
    vectors = np.array([[1, 0], [-1, 0]], dtype=np.float32)
    with pytest.raises(ValueError):
        recommender.search_vector(vectors, ["a", "b"], ["a", "b"])


# ---------- Excluding favourites ----------

def test_numpy_excludes_favourites():
    query = recommender.search_vector(VECTORS, IDS, ["a", "c"])
    results = recommender.recommend_numpy(VECTORS, IDS, query, ["a", "c"])
    assert [show_id for show_id, _ in results] == ["b"]


def test_faiss_excludes_favourites_and_returns_five_different_ids():
    vectors = unit_rows(20)
    ids = [f"tvmaze-{i}" for i in range(20)]
    index = recommender.build_faiss_index(vectors)
    query = recommender.search_vector(vectors, ids, ["tvmaze-0"])
    found = [show_id for show_id, _ in recommender.recommend_faiss(index, ids, query, ["tvmaze-0"])]
    assert "tvmaze-0" not in found
    assert len(found) == 5
    assert len(set(found)) == 5


# ---------- Invalid selections ----------

def test_selection_rejects_blank_unknown_and_duplicate(monkeypatch, capsys):
    feed_input(monkeypatch, ["", "tvmaze-999", "tvmaze-1", "tvmaze-1", "done"])
    result = main.choose_favourites(SHOWS_BY_ID, [])
    out = capsys.readouterr().out
    assert result == ["tvmaze-1"]
    assert "Enter a show ID, title, done or cancel" in out
    assert "Unknown show ID" in out
    assert "Already selected" in out


def test_done_needs_a_show_and_cancel_keeps_current(monkeypatch, capsys):
    feed_input(monkeypatch, ["done", "tvmaze-2", "cancel"])
    result = main.choose_favourites(SHOWS_BY_ID, ["tvmaze-1"])
    out = capsys.readouterr().out
    assert result == ["tvmaze-1"]
    assert "Choose at least one show" in out
    assert "Selection cancelled" in out


def test_no_fourth_show(monkeypatch, capsys):
    feed_input(monkeypatch, ["tvmaze-1", "tvmaze-2", "tvmaze-3", "tvmaze-4", "done"])
    result = main.choose_favourites(SHOWS_BY_ID, [])
    assert result == ["tvmaze-1", "tvmaze-2", "tvmaze-3"]
    assert "You have selected 3 shows" in capsys.readouterr().out


def test_exact_title_search_keeps_duplicate_titles_apart():
    shows = [
        make_show("tvmaze-10", "The Office"),
        make_show("tvmaze-11", "The Office"),
        make_show("tvmaze-12", "Other"),
    ]
    kind, matches = main.search_titles("  the office ", shows)
    assert kind == "exact"
    assert [show["id"] for show in matches] == ["tvmaze-10", "tvmaze-11"]


def test_title_choice_rejects_unlisted_id(monkeypatch, capsys):
    feed_input(monkeypatch, ["tvmaze-3", "tvmaze-1"])
    chosen = main.choose_from_matches("Alpha", SHOWS)
    assert chosen == "tvmaze-1"
    assert "Please choose a listed ID" in capsys.readouterr().out


# ---------- Cache reuse ----------

def test_cache_is_reused_when_unchanged(tmp_path):
    vectors = unit_rows(len(SHOWS))
    ids = [show["id"] for show in SHOWS]
    recommender.save_cache(vectors, ids, SHOWS, tmp_path)
    status, loaded, loaded_ids = recommender.load_cache(SHOWS, tmp_path)
    assert status == "loaded"
    assert loaded_ids == ids
    assert np.array_equal(loaded, vectors)


def test_cache_is_rejected_after_catalogue_change(tmp_path):
    ids = [show["id"] for show in SHOWS]
    recommender.save_cache(unit_rows(len(SHOWS)), ids, SHOWS, tmp_path)
    changed = [dict(show) for show in SHOWS]
    changed[0]["description"] = "A changed description."
    status, _, _ = recommender.load_cache(changed, tmp_path)
    assert status == "invalid"


def test_missing_cache(tmp_path):
    status, _, _ = recommender.load_cache(SHOWS, tmp_path)
    assert status == "missing"


def test_second_preparation_uses_cache_without_model(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # The relative cache/ folder is created here.
    fake = FakeModel()
    monkeypatch.setattr(recommender, "load_model", lambda: fake)
    main.prepare_embeddings(SHOWS, {})
    assert fake.calls == 1
    assert "Embeddings saved to cache" in capsys.readouterr().out

    def no_model():
        raise AssertionError("the model must not load on a cache hit")

    monkeypatch.setattr(recommender, "load_model", no_model)
    state = {}
    main.prepare_embeddings(SHOWS, state)
    assert f"Loaded cached embeddings for {len(SHOWS)} shows" in capsys.readouterr().out
    assert state["vectors"].shape == (len(SHOWS), recommender.EMBEDDING_SIZE)


# ---------- Invent a show with fake API responses ----------

def test_generate_show_returns_answer_text():
    calls = []
    client = fake_client("Title: Test\nGenre: Drama\nPitch: Words.", calls)
    text = generator.generate_show(client, "test/model", [SHOWS[0]], "space")
    assert text.startswith("Title: Test")
    assert calls[0]["max_tokens"] == 512
    user_text = calls[0]["messages"][-1]["content"]
    assert SHOWS[0]["description"] in user_text
    assert "space" in user_text


def test_empty_answer_raises():
    with pytest.raises(ValueError):
        generator.generate_show(fake_client("", []), "test/model", [SHOWS[0]], "")


def test_missing_key_prints_message(monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    feed_input(monkeypatch, [""])
    main.invent_show(["tvmaze-1"], SHOWS_BY_ID)
    assert "Course API key is missing" in capsys.readouterr().out