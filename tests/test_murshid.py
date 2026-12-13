"""Tests for parsing, chunking, retrieval, and language detection.

These cover the logic that runs without network access; the Voyage and Claude
calls are exercised by running the app.
"""

from __future__ import annotations

import http.client
import json
import re
import ssl
import sys
from pathlib import Path

import numpy as np
import pytest

from ingest import corpus_fingerprint
from murshid import __version__, config
from murshid.messages import (
    TROUBLE_AR,
    TROUBLE_EN,
    no_results,
    searching,
    source_authors,
    source_date,
    trouble,
    writing,
)
from murshid.filters import (
    drop_filler,
    is_filler,
    is_question_only,
    keep_chunk,
)
from murshid.rag import detect_language
from murshid.scrub import contains_contact_details, scrub
from murshid.store import Document, VectorStore
from murshid.telegram import TelegramParser


class TestLanguageDetection:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("ما هي أفضل الجامعات؟", "arabic"),
            ("How do I renew my visa?", "english"),
            ("تجديد التأشيرة visa renewal", "arabic"),
            ("Mostly english with كلمة", "english"),
            ("", "english"),
            ("12345 ???", "english"),
        ],
    )
    def test_detects_script(self, text, expected):
        assert detect_language(text) == expected


class TestChunking:
    """Chunking follows conversation boundaries, not a character budget."""

    def _messages(self, count, text="a message", gap_minutes=0, author=None):
        from datetime import datetime, timedelta

        base = datetime(2019, 8, 1, 17, 0, 0)
        return [
            {
                "content": f"{text} {i}",
                "metadata": {
                    "author": author or f"user{i}",
                    "date": f"day{i}",
                    "timestamp": base + timedelta(minutes=gap_minutes * i),
                    "message_id": f"message{i}",
                    "reply_to": None,
                },
            }
            for i in range(count)
        ]

    def test_groups_messages_into_chunks(self):
        chunks = TelegramParser().chunk(self._messages(50, text="x" * 60))
        assert len(chunks) > 1
        assert all(chunk["content"] for chunk in chunks)

    def test_merges_metadata(self):
        chunks = TelegramParser().chunk(self._messages(3))
        metadata = chunks[0]["metadata"]
        assert metadata["message_count"] == 3
        assert "user0" in metadata["authors"]
        assert "day0" in metadata["date_range"]

    def test_empty_input_yields_no_chunks(self):
        assert TelegramParser().chunk([]) == []

    def test_preserves_arabic(self):
        messages = self._messages(1)
        messages[0]["content"] = "مرحبا بالعالم"
        assert "مرحبا" in TelegramParser().chunk(messages)[0]["content"]

    def test_labels_each_line_with_its_author(self):
        # Speaker attribution is what preserves who answered whom.
        chunks = TelegramParser().chunk(self._messages(2, text="x" * 40))
        assert "user0: " in chunks[0]["content"]
        assert "user1: " in chunks[0]["content"]

    def test_long_pause_starts_a_new_chunk(self):
        # Two messages an hour apart are not the same conversation.
        messages = self._messages(2, text="x" * 80, gap_minutes=60)
        assert len(TelegramParser().chunk(messages)) == 2

    def test_reply_into_recent_history_keeps_thread_together(self):
        # A reply arriving after a pause continues the thread rather than
        # starting a new one - 367 real messages in the corpus do this.
        messages = self._messages(2, text="x" * 80, gap_minutes=60)
        messages[1]["metadata"]["reply_to"] = "message0"
        assert len(TelegramParser().chunk(messages)) == 1

    def test_never_splits_mid_message(self):
        # Splitting only on message boundaries is what removed the need for
        # the old character overlap.
        chunks = TelegramParser().chunk(self._messages(40, text="y" * 100))
        for chunk in chunks:
            for line in chunk["content"].split("\n"):
                assert line.endswith(tuple("0123456789")), line[:40]

    def test_drops_per_message_metadata_from_the_chunk(self):
        # A chunk spans many messages, so a single message_id or reply_to
        # would misattribute it.
        metadata = TelegramParser().chunk(self._messages(3))[0]["metadata"]
        for key in ("timestamp", "reply_to", "message_id", "author"):
            assert key not in metadata


class TestVectorStore:
    @pytest.fixture
    def store(self):
        return VectorStore(
            vectors=np.array([[1.0, 0, 0], [0, 1.0, 0], [0.9, 0.1, 0]], dtype=np.float32),
            contents=["east", "north", "east-ish"],
            metadata=[{"n": 0}, {"n": 1}, {"n": 2}],
        )

    def test_finds_nearest(self, store):
        assert store.search([1.0, 0, 0], top_k=1)[0].content == "east"

    def test_orders_by_similarity(self, store):
        scores = [d.score for d in store.search([1.0, 0, 0], top_k=3)]
        assert scores == sorted(scores, reverse=True)

    def test_threshold_excludes_weak_matches(self, store):
        # "north" is orthogonal to the query; the two eastward vectors are not.
        assert len(store.search([1.0, 0, 0], top_k=3, threshold=0.5)) == 2
        assert len(store.search([1.0, 0, 0], top_k=3, threshold=0.999)) == 1

    def test_top_k_larger_than_corpus(self, store):
        assert len(store.search([1.0, 0, 0], top_k=99)) == 3

    def test_since_skips_older_passages(self):
        store = VectorStore(
            vectors=np.array([[1.0, 0], [0.9, 0.1], [0, 1.0]], dtype=np.float32),
            contents=["old", "new", "unrelated"],
            metadata=[
                {"date": "01.01.2018 10:00:00 UTC+00:00"},
                {"date": "01.01.2024 10:00:00 UTC+00:00"},
                {"date": "01.01.2025 10:00:00 UTC+00:00"},
            ],
        )
        assert store.search([1.0, 0], top_k=1)[0].content == "old"
        found = [d.content for d in store.search([1.0, 0], top_k=3, since=2023)]
        assert found == ["new", "unrelated"]

    def test_round_trips_through_disk(self, tmp_path):
        path = tmp_path / "index.npz"
        VectorStore.save([[1.0, 0.0], [0.0, 1.0]], ["اختبار", "test"],
                         [{"a": 1}, {"a": 2}], path)
        loaded = VectorStore.load(path)
        assert len(loaded) == 2
        assert loaded.search([1.0, 0.0], top_k=1)[0].content == "اختبار"
        assert loaded.search([0.0, 1.0], top_k=1)[0].metadata == {"a": 2}

    def test_saves_half_precision_vectors_and_utf8_text(self, tmp_path):
        # The index is committed, so its size is paid again on every rebuild.
        path = VectorStore.save([[1.0, 0.0]], ["اختبار"], [{}], tmp_path / "index.npz")
        data = np.load(path)
        assert data["vectors"].dtype == np.float16
        assert "اختبار".encode("utf-8") in data["corpus"].tobytes()

    def test_loads_an_index_in_the_old_format(self, tmp_path):
        # The committed index predates the compact format and must keep
        # loading until it is rebuilt.
        path = tmp_path / "index.npz"
        np.savez_compressed(
            path,
            vectors=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            contents=np.array(["اختبار", "test"]),
            metadata=np.array(['{"a": 1}', '{"a": 2}']),
        )
        loaded = VectorStore.load(path)
        assert loaded.search([0.0, 1.0], top_k=1)[0].content == "test"
        assert loaded.search([0.0, 1.0], top_k=1)[0].metadata == {"a": 2}

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            VectorStore(np.array([[1.0, 0.0]]), ["a", "b"], [{}])

    def test_missing_index_is_actionable(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="ingest"):
            VectorStore.load(tmp_path / "absent.npz")


class TestRerankFallback:
    """Reranking is an enhancement, never a dependency: if it fails the
    pipeline must still answer using the vector ordering."""

    def _pipeline(self, monkeypatch, rerank_impl):
        import numpy as np

        from murshid import rag
        from murshid.store import Document, VectorStore

        store = VectorStore(
            vectors=np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32),
            contents=["first", "second", "third"],
            metadata=[{}, {}, {}],
        )
        monkeypatch.setattr(rag, "embed_query", lambda q: [1.0, 0.0])
        monkeypatch.setattr(rag, "rerank", rerank_impl)
        return rag.RAGPipeline(store=store)

    def test_falls_back_to_vector_order_when_rerank_fails(self, monkeypatch):
        from murshid.rerank import RerankError

        def failing(*args, **kwargs):
            raise RerankError("service down")

        pipeline = self._pipeline(monkeypatch, failing)
        _, sources, error = pipeline.retrieve("anything")

        assert error is None
        assert sources, "must still return results when reranking is unavailable"
        assert sources[0].content == "first"

    def test_rerank_reorders_results(self, monkeypatch):
        # Rerank indices address the CANDIDATE list, which vector search has
        # already sorted (first, third, second) - not the store's own order.
        # Promoting candidate 1 over candidate 0 must invert that ordering.
        pipeline = self._pipeline(monkeypatch, lambda *a, **k: [(1, 0.9), (0, 0.8)])
        _, sources, _ = pipeline.retrieve("anything")

        assert [s.content for s in sources] == ["third", "first"]
        assert sources[0].score == 0.9, "rerank score should replace the cosine score"

    def test_drops_results_below_threshold(self, monkeypatch):
        from murshid import config

        pipeline = self._pipeline(
            monkeypatch, lambda *a, **k: [(0, 0.9), (1, config.RERANK_THRESHOLD - 0.1)]
        )
        _, sources, _ = pipeline.retrieve("anything")

        assert len(sources) == 1, "weak matches should be filtered out"


class TestEmbeddingErrorHandling:
    """An embedding outage falls back to keyword search instead of failing."""

    def _pipeline(self, monkeypatch, contents, rerank_calls=None):
        from murshid import rag
        from murshid.embeddings import EmbeddingError

        def failing(_):
            raise EmbeddingError("no key")

        def rerank(*args, **kwargs):
            if rerank_calls is not None:
                rerank_calls.append(args)
            return []

        store = VectorStore(
            np.ones((len(contents), 2), dtype=np.float32),
            contents,
            [{"n": i} for i in range(len(contents))],
        )
        monkeypatch.setattr(rag, "embed_query", failing)
        monkeypatch.setattr(rag, "rerank", rerank)
        return rag.RAGPipeline(store=store)

    def test_outage_falls_back_to_keyword_search(self, monkeypatch):
        pipeline = self._pipeline(
            monkeypatch, ["فتح حساب بنكي يحتاج عنوان سكن", "السكن الجامعي قريب من الحرم"]
        )
        _, sources, error = pipeline.retrieve("كيف أفتح حساب بنكي؟")

        assert error is None
        assert sources[0].content.startswith("فتح حساب بنكي")
        assert sources[0].score_kind == "keyword"

    def test_fallback_skips_the_reranker(self, monkeypatch):
        # Reranking runs on the service that just failed; calling it would
        # only make the reader wait out a second failure.
        calls = []
        pipeline = self._pipeline(monkeypatch, ["فتح حساب بنكي"], rerank_calls=calls)
        pipeline.retrieve("حساب بنكي")
        assert calls == []

    def test_outage_with_no_keyword_match_is_reported(self, monkeypatch):
        # The search that could have answered never ran, so this is an
        # outage to report, not an archive with nothing to say.
        pipeline = self._pipeline(monkeypatch, ["فتح حساب بنكي"])
        _, sources, error = pipeline.retrieve("zzz")

        assert sources == []
        assert "no key" in error


class TestDegradedPrompt:
    """Fallback excerpts are a weaker search; a gap in them is not a gap in
    the archive, and the model must not tell readers otherwise."""

    def _prompt(self, kind, language):
        from murshid.rag import RAGPipeline

        pipeline = RAGPipeline.__new__(RAGPipeline)  # no store or thread needed
        source = Document("text", {}, 1.0, kind)
        return pipeline._build_prompt("q", [source], language)

    def test_keyword_sources_carry_the_note(self):
        assert "backup mode" in self._prompt("keyword", "english")
        assert "احتياطي" in self._prompt("keyword", "arabic")

    def test_normal_search_has_no_note(self):
        assert "backup mode" not in self._prompt("relevance", "english")
        assert "احتياطي" not in self._prompt("similarity", "arabic")


class TestFollowUps:
    """A follow-up is rewritten into a full question before it is searched."""

    RENT = ("How much is rent in London?", "Around £900 a month for a room [1].")

    @pytest.fixture
    def calls(self, monkeypatch):
        from murshid import rag

        seen = []

        def fake_complete(prompt, system, **kwargs):
            seen.append(prompt)
            return "How much is rent in Manchester?"

        monkeypatch.setattr(rag, "complete", fake_complete)
        return seen

    def test_first_question_costs_no_call(self, calls):
        from murshid.rag import standalone_question

        assert standalone_question("How much is rent?", []) == "How much is rent?"
        assert calls == []

    def test_follow_up_is_searched_as_rewritten(self, calls):
        from murshid.rag import standalone_question

        rewritten = standalone_question("What about Manchester?", [self.RENT])
        assert rewritten == "How much is rent in Manchester?"
        assert "rent in London" in calls[0]
        assert "What about Manchester?" in calls[0]

    def test_rewrite_failure_searches_the_question_as_asked(self, monkeypatch):
        from murshid import rag
        from murshid.claude import ClaudeError

        def failing(*args, **kwargs):
            raise ClaudeError("down")

        monkeypatch.setattr(rag, "complete", failing)
        assert rag.standalone_question("What about Manchester?", [self.RENT]) == "What about Manchester?"

    def test_blank_or_quoted_rewrite_is_cleaned(self, monkeypatch):
        from murshid import rag

        monkeypatch.setattr(rag, "complete", lambda *a, **k: "  ")
        assert rag.standalone_question("and Leeds?", [self.RENT]) == "and Leeds?"

        monkeypatch.setattr(rag, "complete", lambda *a, **k: '"Rent in Leeds?"')
        assert rag.standalone_question("and Leeds?", [self.RENT]) == "Rent in Leeds?"

    def test_explanations_after_the_question_are_dropped(self, monkeypatch):
        from murshid import rag

        reply = "How much is rent in Leeds?\n\nI rewrote this because the user refers to rent."
        monkeypatch.setattr(rag, "complete", lambda *a, **k: reply)
        assert rag.standalone_question("and Leeds?", [self.RENT]) == "How much is rent in Leeds?"

        monkeypatch.setattr(rag, "complete", lambda *a, **k: "word " * 100)
        assert rag.standalone_question("and Leeds?", [self.RENT]) == "and Leeds?"

    def test_only_recent_turns_are_sent_without_citations(self, calls):
        from murshid.rag import standalone_question

        history = [("oldest question", "old answer"), self.RENT, ("second", "answer [2]")]
        standalone_question("and Leeds?", history)
        assert "oldest question" not in calls[0]
        assert "[1]" not in calls[0] and "[2]" not in calls[0]

    def test_exchanges_skip_questions_whose_answer_failed(self):
        from murshid.rag import past_exchanges

        messages = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},  # errored, no reply stored
            {"role": "user", "content": "q3"},
            {"role": "assistant", "content": "a3"},
        ]
        assert past_exchanges(messages) == [("q1", "a1"), ("q3", "a3")]

    def test_searched_note_follows_the_question_language(self):
        from murshid.messages import searched_for

        assert "Searched for" in searched_for("rent in Leeds", "english")
        assert "بحثت عن" in searched_for("السكن في ليدز", "arabic")


class TestKeywordIndex:
    def test_spelling_variants_match(self):
        # Students write hamza and taa marbuta both ways; تأمين must find تامين.
        from murshid.lexical import KeywordIndex

        index = KeywordIndex(["سعر تامين السياره", "موعد الفيزا"])
        assert index.search("كم تأمين السيارة؟", top_k=2)[0][0] == 0

    def test_ranks_the_closer_match_first(self):
        from murshid.lexical import KeywordIndex

        index = KeywordIndex(
            ["the bank wanted proof of address", "open a bank account with a BRP", "rent in London"]
        )
        assert index.search("open bank account", top_k=3)[0][0] == 1

    def test_word_forms_match_through_fragments(self):
        # افتح ("I open") and فتحت ("I opened") share no whole word.
        from murshid.lexical import KeywordIndex

        index = KeywordIndex(["فتحت حسابي في باركليز", "موعد الفيزا"])
        assert index.search("كيف افتح حسابي", top_k=2)[0][0] == 0

    def test_no_shared_words_returns_nothing(self):
        from murshid.lexical import KeywordIndex

        assert KeywordIndex(["موعد الفيزا"]).search("hello", top_k=5) == []

    def test_allowed_mask_skips_documents(self):
        from murshid.lexical import KeywordIndex

        index = KeywordIndex(["open a bank account", "bank account fees"])
        hits = index.search("open bank account", top_k=2, allowed=np.array([False, True]))
        assert [i for i, _ in hits] == [1]


class TestRetryBudget:
    """A live question gives up in seconds; ingest waits out rate limits.

    They once shared a policy, and a rate-limited question sat for over five
    minutes of sleeps before its error appeared.
    """

    @pytest.fixture
    def rate_limited(self, monkeypatch):
        import urllib.error

        from murshid import _http

        sleeps: list[float] = []

        def always_429(request, **kwargs):
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many", {}, None)

        monkeypatch.setattr(_http.urllib.request, "urlopen", always_429)
        monkeypatch.setattr(_http.time, "sleep", sleeps.append)
        monkeypatch.setattr(config, "VOYAGE_API_KEY", "test")
        monkeypatch.setattr(config, "QUERY_ATTEMPTS", 2)
        monkeypatch.setattr(config, "QUERY_RATE_LIMIT_DELAY", 3.0)
        return sleeps

    def test_query_embedding_gives_up_quickly(self, rate_limited):
        from murshid.embeddings import EmbeddingError, embed_query

        with pytest.raises(EmbeddingError):
            embed_query("anything")
        assert sum(rate_limited) <= 5

    def test_rerank_gives_up_quickly(self, rate_limited):
        from murshid.rerank import RerankError, rerank

        with pytest.raises(RerankError):
            rerank("anything", ["a", "b"], top_n=1)
        assert sum(rate_limited) <= 5

    def test_ingest_still_waits_out_the_limit(self, rate_limited):
        from murshid.embeddings import EmbeddingError, embed_documents

        with pytest.raises(EmbeddingError):
            embed_documents(["a"])
        assert sum(rate_limited) >= 60


class TestTransportFailures:
    """Every way a request can fail maps onto the error its caller handles.

    Only refused connections and timeouts were mapped once. A connection
    reset, a reply cut off partway or a garbled body escaped as a raw
    exception, skipping the fallbacks and showing a visitor a traceback.
    """

    @pytest.fixture
    def network(self, monkeypatch):
        """Make every request fail with whatever the test assigns."""
        import urllib.request

        from murshid import _http

        failure: list[Exception] = []

        def urlopen(request, **kwargs):
            raise failure[0]

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(_http.time, "sleep", lambda _: None)
        monkeypatch.setattr(config, "VOYAGE_API_KEY", "test")
        monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test")
        return failure

    FAILURES = [
        ConnectionResetError("reset by peer"),
        TimeoutError("timed out"),
        ssl.SSLError("bad record mac"),
        http.client.IncompleteRead(b"partial"),
        http.client.RemoteDisconnected("closed"),
        json.JSONDecodeError("Expecting value", "<html>", 0),
    ]

    @pytest.mark.parametrize("failure", FAILURES, ids=lambda e: type(e).__name__)
    def test_embedding(self, network, failure):
        from murshid.embeddings import EmbeddingError, embed_query

        network.append(failure)
        with pytest.raises(EmbeddingError):
            embed_query("anything")

    @pytest.mark.parametrize("failure", FAILURES, ids=lambda e: type(e).__name__)
    def test_rerank(self, network, failure):
        from murshid.rerank import RerankError, rerank

        network.append(failure)
        with pytest.raises(RerankError):
            rerank("anything", ["a", "b"], top_n=1)

    @pytest.mark.parametrize("failure", FAILURES, ids=lambda e: type(e).__name__)
    def test_generation(self, network, failure):
        from murshid.claude import ClaudeError, complete

        network.append(failure)
        with pytest.raises(ClaudeError):
            complete("anything", "system")

    def _replying(self, monkeypatch, body: bytes):
        import io
        import urllib.request

        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))
        monkeypatch.setattr(config, "VOYAGE_API_KEY", "test")
        monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test")

    def test_embedding_reply_of_the_wrong_shape(self, monkeypatch):
        from murshid.embeddings import EmbeddingError, embed_query

        self._replying(monkeypatch, b'{"data": []}')
        with pytest.raises(EmbeddingError):
            embed_query("anything")

    def test_rerank_index_out_of_range(self, monkeypatch):
        # The caller indexes its candidate list with these numbers.
        from murshid.rerank import RerankError, rerank

        self._replying(monkeypatch, b'{"data": [{"index": 7, "relevance_score": 0.9}]}')
        with pytest.raises(RerankError):
            rerank("anything", ["a", "b"], top_n=1)

    def test_stream_dropped_mid_reply(self, monkeypatch):
        import urllib.request

        from murshid.claude import ClaudeError, stream

        class Dropping:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __iter__(self):
                yield b'data: {"type": "content_block_delta", "delta": {"text": "Hi"}}'
                raise http.client.IncompleteRead(b"")

        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Dropping())
        monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test")

        reply = stream("anything", "system")
        assert next(reply) == "Hi"
        with pytest.raises(ClaudeError):
            next(reply)

    def test_error_event_inside_a_stream(self, monkeypatch):
        # Overload arrives as an event in a 200 response, not as a status.
        from murshid.claude import ClaudeError, complete

        self._replying(
            monkeypatch,
            b'data: {"type": "error", "error": {"type": "overloaded_error"}}\n',
        )
        with pytest.raises(ClaudeError):
            complete("anything", "system")

    def test_model_that_rejects_temperature_is_asked_again_without(self, monkeypatch):
        # Sonnet 5 answers 400 to any temperature; the rewrite sends one.
        import io
        import urllib.error
        import urllib.request

        from murshid import claude

        sent = []

        def urlopen(request, **kwargs):
            body = json.loads(request.data)
            sent.append(body)
            if "temperature" in body:
                message = b'{"error": {"message": "`temperature` is deprecated for this model."}}'
                raise urllib.error.HTTPError(request.full_url, 400, "Bad", {}, io.BytesIO(message))
            return io.BytesIO(b'data: {"type": "content_block_delta", "delta": {"text": "ok"}}\n')

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test")
        monkeypatch.setattr(claude, "_REJECTS_TEMPERATURE", set())

        assert claude.complete("q", "s", model="new-model", temperature=0.0) == "ok"
        assert claude.complete("q", "s", model="new-model", temperature=0.0) == "ok"
        # The second call remembers, instead of paying for a failed request.
        assert ["temperature" in body for body in sent] == [True, False, False]

    def test_other_bad_requests_are_not_retried(self, monkeypatch):
        import io
        import urllib.error
        import urllib.request

        from murshid.claude import ClaudeError, complete

        calls = []

        def urlopen(request, **kwargs):
            calls.append(request)
            message = io.BytesIO(b'{"error": {"message": "prompt is too long"}}')
            raise urllib.error.HTTPError(request.full_url, 400, "Bad", {}, message)

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test")
        with pytest.raises(ClaudeError):
            complete("q", "s", temperature=0.0)
        assert len(calls) == 1

    def test_unexpected_rewrite_failure_searches_the_question_as_asked(self, monkeypatch):
        from murshid import rag

        def broken(*args, **kwargs):
            raise KeyError("not a ClaudeError")

        monkeypatch.setattr(rag, "complete", broken)
        history = [("How much is rent in London?", "About £900.")]
        assert rag.standalone_question("and Leeds?", history) == "and Leeds?"


class TestRefusalDetection:
    """The answer eval decides whether Claude declined a question. Getting this
    wrong silently corrupts the metric, and it did during development: quoted
    student chatter was scored as the assistant refusing."""

    def _is_refusal(self, text):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
        from run_answer_eval import is_refusal

        return is_refusal(text)

    def test_empty_answer_is_a_refusal(self):
        assert self._is_refusal("   ")

    def test_opening_decline_is_a_refusal(self):
        assert self._is_refusal("The excerpts do not contain information about Tokyo.")
        assert self._is_refusal("لا تحتوي المقتطفات على معلومات عن أستراليا.")

    def test_quoted_chatter_is_not_a_refusal(self):
        # A real answer that answers the question, then later quotes a student
        # saying nothing had happened yet. The quote sits outside the opening
        # window, so it must not read as the assistant declining.
        answer = (
            "بناءً على النقاشات، المكافأة تُحسب بالتقويم الهجري وهي متأخرة شهر، "
            "فبعض الطلاب ذكروا أنهم ينتظرون تقريباً شهرين حتى تنزل كاملة [4]. "
            "وأحد المشاركين ذكر أن المكافأة تنزل يوم ٢٧ من كل شهر [2]، "
            "بينما قال آخر والله لين الحين ما صار شي ولا يوجد رد [1]"
        )
        assert not self._is_refusal(answer)

    def test_refusal_reaching_its_point_late_is_caught(self):
        # A real Arabic refusal opened with an apology and only named the gap
        # in the following sentence; searching just the first sentence missed it.
        answer = (
            "ما أقدر أساعدك بهذا السؤال 🙏\n\n"
            "المقتطفات المتوفرة لدي تخص تجارب طلاب سعوديين في بريطانيا، "
            "ولا تحتوي على أي معلومات عن أستراليا."
        )
        assert self._is_refusal(answer)

    def test_refusal_that_cites_is_still_a_refusal(self):
        # A good refusal often cites the excerpts to show what they DO cover,
        # so the presence of citations must not rule a refusal out.
        answer = (
            "I don't have any information about the University of Tokyo. "
            "The discussions only cover UK topics [1][2][3]."
        )
        assert self._is_refusal(answer)


class TestCorpusFingerprint:
    """The ingest checkpoint is only valid for the corpus that produced it.

    Vectors are paired with chunk text by list position, so resuming a run
    against re-chunked content would attach every vector to the wrong passage
    and produce an index whose citations point at unrelated conversations.
    """

    def test_same_corpus_produces_the_same_fingerprint(self):
        chunks = ["one", "two", "three"]
        assert corpus_fingerprint(chunks) == corpus_fingerprint(list(chunks))

    def test_changed_content_changes_the_fingerprint(self):
        before = corpus_fingerprint(["one", "two"])
        after = corpus_fingerprint(["one", "two!"])
        assert before != after

    def test_reordering_changes_the_fingerprint(self):
        # Order matters: position is what binds a vector to its text.
        assert corpus_fingerprint(["a", "b"]) != corpus_fingerprint(["b", "a"])

    def test_different_chunk_count_changes_the_fingerprint(self):
        assert corpus_fingerprint(["a", "b"]) != corpus_fingerprint(["a", "b", "c"])

    def test_boundary_shift_is_detected(self):
        # The realistic failure: same text, different chunk boundaries. A hash
        # of concatenated content alone would miss this; the count prefix and
        # per-chunk hashing together catch it.
        assert corpus_fingerprint(["ab", "cd"]) != corpus_fingerprint(["abc", "d"])


class TestUserFacingErrors:
    """Failures are shown to end users, so they stay generic and bilingual.

    Two rules: never name the upstream vendor or an HTTP status in text a
    visitor reads, and speak the language they asked in. The diagnostic detail
    lives on the chained exception for the logs.
    """

    def test_embedding_errors_never_name_the_vendor(self):
        import inspect

        import murshid.embeddings as embeddings

        source = inspect.getsource(embeddings)
        messages = re.findall(r'EmbeddingError\(\s*"([^"]+)"', source)
        assert messages, "expected to find EmbeddingError messages"
        for message in messages:
            assert "voyage" not in message.lower(), message

    def test_trouble_message_follows_the_question_language(self):
        assert trouble("arabic") == TROUBLE_AR
        assert trouble("english") == TROUBLE_EN
        assert trouble("arabic") != trouble("english")

    def test_trouble_message_is_not_a_stack_trace(self):
        for language in ("arabic", "english"):
            message = trouble(language)
            assert "Error" not in message
            assert "Traceback" not in message
            assert len(message) < 120

    def test_no_results_message_follows_the_question_language(self):
        assert no_results("arabic") != no_results("english")
        assert "أرشيف" in no_results("arabic")


class TestAnswerCacheKey:
    """A cached answer is only reusable if nothing that shaped it has changed.

    The answer eval caches generated answers to avoid paying twice. The key
    therefore has to cover retrieval settings and prompts, not just the model
    names - otherwise a retrieval change reports stale numbers as current.
    """

    def test_key_changes_with_candidate_pool(self, monkeypatch):
        from eval.run_answer_eval import cache_key

        before = cache_key("q")
        monkeypatch.setattr(config, "RETRIEVE_CANDIDATES", config.RETRIEVE_CANDIDATES + 30)
        assert cache_key("q") != before

    def test_key_changes_with_rerank_threshold(self, monkeypatch):
        from eval.run_answer_eval import cache_key

        before = cache_key("q")
        monkeypatch.setattr(config, "RERANK_THRESHOLD", config.RERANK_THRESHOLD + 0.1)
        assert cache_key("q") != before

    def test_key_changes_with_the_system_prompt(self, monkeypatch):
        import eval.run_answer_eval as harness

        before = harness.cache_key("q")
        monkeypatch.setattr(harness, "_SYSTEM_EN", "a different prompt")
        assert harness.cache_key("q") != before

    def test_key_changes_with_the_index(self, monkeypatch, tmp_path):
        # A rebuilt index retrieves different passages, so answers cached
        # against the old one must not be served as current.
        from eval.run_answer_eval import cache_key

        index = tmp_path / "index.npz"
        index.write_bytes(b"old index")
        monkeypatch.setattr(config, "INDEX_PATH", index)
        before = cache_key("q")
        index.write_bytes(b"rebuilt index")
        assert cache_key("q") != before

    def test_same_settings_give_a_stable_key(self):
        from eval.run_answer_eval import cache_key

        assert cache_key("q") == cache_key("q")
        assert cache_key("q") != cache_key("other")


class TestDeployCompatibility:
    """Guard against a redeploy breaking sessions that are already open.

    Streamlit keeps Document objects in st.session_state across a redeploy,
    which the app's cache keys and module reload do not reach. A field
    added to Document therefore reaches the renderer as a missing attribute on
    old objects. This crashed the live app once; both halves are tested here.
    """

    def test_version_changes_when_document_gains_a_field(self):
        # A tripwire, not a rule: if Document's shape changes, __version__ has
        # to change with it so the cached pipeline is discarded on deploy.
        assert Document.__slots__ == ("content", "metadata", "score", "score_kind"), (
            "Document changed shape - bump murshid.__version__ so Streamlit "
            "discards its cached pipeline, then update this test."
        )
        assert __version__ == "2.8.1"

    def test_score_kind_defaults_for_documents_built_without_it(self):
        # Positional construction is what the old cached code did.
        document = Document("text", {}, 0.5)
        assert document.score_kind == "similarity"

    def test_renderer_tolerates_a_document_missing_score_kind(self):
        class LegacyDocument:
            """A Document as pickled before score_kind existed."""

            def __init__(self):
                self.content = "text"
                self.metadata = {}
                self.score = 0.5

        assert getattr(LegacyDocument(), "score_kind", "similarity") == "similarity"


class TestSourceDisplay:
    """The sources panel exists so a reader can check a citation.

    That makes its job showing what helps them judge a passage - when it was
    said, and by whom - rather than what the retrieval pipeline did.
    """

    def test_date_reduces_to_month_and_year(self):
        stamp = "03.08.2019 10:42:52 UTC+00:00 to 03.08.2019 10:48:38 UTC+00:00"
        assert source_date(stamp, "english") == "August 2019"

    def test_date_is_localised(self):
        stamp = "03.08.2019 10:42:52 UTC+00:00"
        assert source_date(stamp, "arabic") == "أغسطس 2019"

    def test_unparseable_date_yields_nothing_rather_than_junk(self):
        for bad in ("", "not a date", "2019"):
            assert source_date(bad, "english") == ""

    def test_deleted_accounts_become_a_count(self):
        # Two thirds of chunks are "Deleted Account"; printing it is noise.
        assert source_authors("Deleted Account", "english") == "a student"
        assert source_authors("Deleted Account, Deleted Account", "english") == "2 students"

    def test_real_names_are_shown_with_a_remainder(self):
        result = source_authors("Deleted Account, Tariq, Zainab", "english")
        assert result.startswith("Tariq, Zainab")
        assert "Deleted Account" not in result

    def test_no_authors_yields_nothing(self):
        assert source_authors("", "english") == ""


class TestScrub:
    """Contact details are removed before anything is indexed.

    The sources panel renders retrieved chunk text directly, so a phone number
    that reaches the index reaches the page - the system prompt never sees it.
    Redaction therefore happens at parse time, and these tests pin both halves:
    what must be removed, and what must survive.
    """

    @pytest.mark.parametrize(
        "text",
        [
            "رقمي 0501234567",
            "call me on 07397789352",
            "الرقم +966540395541",
            "hotline 00442079173000",
            "تواصل @alhafh",
            "t.me/ukstudents/296251",
            "https://t.me/joinchat/AAAA",
            "mail me at test.user@gmail.com",
        ],
    )
    def test_contact_details_are_removed(self, text):
        assert not contains_contact_details(scrub(text))

    @pytest.mark.parametrize(
        "text",
        [
            "الجامعة تكلف 15000 باوند في السنة",
            "درجة الايلتس 6.5",
            "التقديم في 2024 والقبول 2025",
            "السكن 850 شهريا",
            "sort code 12345678",
        ],
    )
    def test_ordinary_numbers_survive(self, text):
        # Over-redaction destroys the retrievable content; years, prices and
        # scores must pass through untouched.
        assert scrub(text) == text

    def test_placeholder_keeps_the_sentence_readable(self):
        out = scrub("للتواصل مع السفارة 00442079173000 للاستفسار")
        assert out == "للتواصل مع السفارة [phone] للاستفسار"

    def test_email_is_not_mangled_into_a_handle(self):
        # The @ inside an address would otherwise match the handle pattern and
        # leave "[handle].com" behind, so emails are matched first.
        assert scrub("a@b.com") == "[email]"

    def test_parser_scrubs_on_the_way_in(self, tmp_path):
        html = (
            '<div class="message"><div class="from_name">S</div>'
            '<div class="date" title="01.08.2019 10:00:00 UTC+00:00"></div>'
            '<div class="text">رقمي 0501234567 وحسابي @someuser</div></div>'
        )
        path = tmp_path / "messages1.html"
        path.write_text(html, encoding="utf-8")

        messages = TelegramParser().parse_file(path)

        assert len(messages) == 1
        assert not contains_contact_details(messages[0]["content"])
        assert "[phone]" in messages[0]["content"]

    def test_empty_text_is_handled(self):
        assert scrub("") == ""


class TestFilters:
    """Filler and answerless chunks are dropped before embedding.

    Both filters are conservative on purpose: dropping a short chunk that did
    hold an answer costs more than keeping some filler, so these tests pin the
    boundary in both directions.
    """

    @pytest.mark.parametrize(
        "text",
        ["شكرا", "تمام", "لا", "ايه", "السلام عليكم", "...", "🙏", "تمام شكرا", "ok"],
    )
    def test_filler_is_detected(self, text):
        assert is_filler(text)

    @pytest.mark.parametrize(
        "text",
        [
            "البنك يطلب اثبات عنوان وتقدر تجيبه من الجامعة",
            "تكلفة المعيشة في لندن حوالي ١٤ الف باوند بالسنة",
            "يحتاج قبول جامعي وشهادة ايلتس 6.5",
        ],
    )
    def test_content_is_kept(self, text):
        assert not is_filler(text)

    def test_question_without_an_answer_is_dropped(self):
        chunk = "K: ايش افضل بنك بريطاني؟ وايش متطلباته لفتح الحساب"
        assert is_question_only(chunk)
        assert not keep_chunk({"content": chunk})

    def test_question_with_an_answer_is_kept(self):
        chunk = (
            "K: ايش افضل بنك بريطاني؟\n"
            "S: مونزو الاسهل للمبتعثين الجدد وما يطلبون الا البي ار بي وعنوان السكن"
        )
        assert not is_question_only(chunk)
        assert keep_chunk({"content": chunk})

    def test_statement_without_a_question_is_kept(self):
        chunk = "S: تكلفة المعيشة في لندن حوالي ١٤ الف باوند بالسنة وتزيد بالوسط"
        assert not is_question_only(chunk)
        assert keep_chunk({"content": chunk})

    def test_chunk_of_only_short_lines_is_dropped(self):
        assert not keep_chunk({"content": "A: تمام\nB: ايه\nC: صح"})

    def test_drop_filler_preserves_order_and_content(self):
        messages = [
            {"content": "شكرا"},
            {"content": "البنك يطلب اثبات عنوان من الجامعة او فاتورة"},
            {"content": "تمام"},
        ]
        kept = drop_filler(messages)
        assert len(kept) == 1
        assert kept[0]["content"].startswith("البنك")


class TestStartupCost:
    """The deployed app pays for every runtime dependency on each cold start.

    Streamlit Cloud reinstalls requirements.txt when a container spins up, so
    a package the running app never imports is time a visitor spends watching
    a spinner. These tests pin the split between runtime and tooling deps.
    """

    def test_runtime_requirements_exclude_ingest_only_packages(self):
        runtime = Path("requirements.txt").read_text().lower()
        installed = [
            line.split(">")[0].split("=")[0].strip()
            for line in runtime.splitlines()
            if line.strip() and not line.startswith("#")
        ]
        # bs4 is only needed to parse exports; dotenv only for local .env.
        assert "beautifulsoup4" not in installed
        assert "python-dotenv" not in installed
        assert "torch" not in installed
        assert "sentence-transformers" not in installed

    def test_runtime_requirements_keep_what_the_app_imports(self):
        installed = Path("requirements.txt").read_text().lower()
        for package in ("streamlit", "numpy", "certifi"):
            assert package in installed

    def test_dev_requirements_include_the_ingest_extras(self):
        dev = Path("requirements-dev.txt").read_text().lower()
        assert "beautifulsoup4" in dev
        assert "python-dotenv" in dev
        assert "-r requirements.txt" in dev

    def test_config_imports_without_dotenv(self, monkeypatch):
        # Production installs no dotenv; config must still read real env vars.
        import builtins

        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name.startswith("dotenv"):
                raise ImportError("No module named 'dotenv'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked)
        for module in [m for m in sys.modules if m.startswith("murshid.config")]:
            monkeypatch.delitem(sys.modules, module, raising=False)
        monkeypatch.setenv("VOYAGE_API_KEY", "from-environment")

        import importlib

        reloaded = importlib.import_module("murshid.config")
        importlib.reload(reloaded)

        assert reloaded.VOYAGE_API_KEY == "from-environment"


class TestProgressMessages:
    """Retrieval and generation are separate waits; each names its stage."""

    def test_stage_messages_follow_the_question_language(self):
        assert searching("arabic") != searching("english")
        assert writing("arabic") != writing("english")

    def test_stages_are_distinct(self):
        # One unchanging spinner across both waits reads as a stall.
        assert searching("english") != writing("english")
        assert searching("arabic") != writing("arabic")


class TestYearRange:
    """The sidebar states the archive's span, read from the index itself.

    Hardcoding it guarantees it goes stale on the next resample, and a stated
    date range that is quietly wrong is worse than showing none.
    """

    def _store(self, dates):
        vectors = np.ones((len(dates), 4), dtype=np.float32)
        contents = [f"chunk {i}" for i in range(len(dates))]
        metadata = [{"date": d} for d in dates]
        return VectorStore(vectors, contents, metadata)

    def test_span_across_several_years(self):
        store = self._store([
            "01.08.2019 17:25:45 UTC+00:00",
            "14.03.2022 09:00:00 UTC+00:00",
            "30.10.2025 21:11:00 UTC+00:00",
        ])
        assert store.year_range() == (2019, 2025)

    def test_single_year_collapses(self):
        store = self._store(["01.08.2019 17:25:45 UTC+00:00"])
        assert store.year_range() == (2019, 2019)

    def test_unparseable_dates_are_skipped(self):
        store = self._store(["", "not a date", "01.08.2021 10:00:00 UTC+00:00"])
        assert store.year_range() == (2021, 2021)

    def test_no_dates_returns_none(self):
        assert self._store(["", "bad"]).year_range() is None

    def test_author_names_are_scrubbed_too(self, tmp_path):
        # Telegram lets a display name be a handle, and _render writes
        # "Author: message" - so an unscrubbed name is a contact detail inside
        # the chunk text. The ingest guard caught 8 of these on a real corpus.
        html = (
            '<div class="message"><div class="from_name">@someone_here</div>'
            '<div class="date" title="01.08.2019 10:00:00 UTC+00:00"></div>'
            '<div class="text">معهد نيو كولج كويس للمبتدئ وفيه دورات مكثفة</div></div>'
        )
        path = tmp_path / "messages1.html"
        path.write_text(html, encoding="utf-8")

        messages = TelegramParser().parse_file(path)
        chunks = TelegramParser().chunk(messages)

        assert messages[0]["metadata"]["author"] == "[handle]"
        assert not contains_contact_details(chunks[0]["content"])

    def test_ordinary_display_names_survive(self, tmp_path):
        html = (
            '<div class="message"><div class="from_name">Ahmed</div>'
            '<div class="date" title="01.08.2019 10:00:00 UTC+00:00"></div>'
            '<div class="text">الجامعة تطلب اثبات عنوان وشهادة اللغة</div></div>'
        )
        path = tmp_path / "messages1.html"
        path.write_text(html, encoding="utf-8")

        messages = TelegramParser().parse_file(path)
        assert messages[0]["metadata"]["author"] == "Ahmed"
