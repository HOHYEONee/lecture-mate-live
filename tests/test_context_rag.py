from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

from context_qa import ContextQAService, ContextStore, FakeEmbedder, FakeRAG
from interface_spec.contracts import ModuleError, RAGIndexAPI, TranscriptSegment

SID = "s1"


def seg(i: int, text: str | None = None) -> TranscriptSegment:
    return TranscriptSegment(SID, f"t{i}", i * 1000, i * 1000 + 900, text or f"스택 프레임 설명 {i}")


class ThreadRecordingRAG(FakeRAG):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.thread_names: set[str] = set()

    def index_transcript(self, segment):
        self.thread_names.add(threading.current_thread().name)
        return super().index_transcript(segment)


class FlushFailingRAG(FakeRAG):
    def flush_pending(self):
        self.calls.append("flush_pending")
        raise RuntimeError("flush broke")


class OtherEmbedder(FakeEmbedder):
    model_name = "other-embedder"


class RAGWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.session_dir = Path(self._tmp.name)
        self.errors: list[ModuleError] = []
        self.services: list[ContextQAService] = []

    def tearDown(self) -> None:
        for service in self.services:
            service.drain_and_stop()
        self._tmp.cleanup()

    def run_session(self, rag, segments) -> ContextQAService:
        service = ContextQAService(rag=rag)
        self.services.append(service)
        queue: Queue = Queue()
        service.start(SID, str(self.session_dir), queue, lambda e: None, self.errors.append)
        for s in segments:
            queue.put(s)
        service.drain_and_stop()
        return service

    def reopen(self) -> ContextStore:
        return ContextStore(SID, self.session_dir / "metadata.db")

    def codes(self) -> list[str]:
        return [e.code for e in self.errors]

    def test_fake_rag_satisfies_protocol_methods(self) -> None:
        for name in ("start", "index_transcript", "search", "flush_pending", "stop"):
            self.assertTrue(callable(getattr(FakeRAG, name)))
            self.assertTrue(hasattr(RAGIndexAPI, name))

    def test_chunks_are_saved_with_embeddings(self) -> None:
        rag = FakeRAG()
        self.run_session(rag, [seg(i) for i in range(3)])
        with self.reopen() as store:
            self.assertEqual(store.count("text_chunks"), 3)
            self.assertEqual(store.count("chunk_embeddings"), 3)
            chunks = store.load_chunks()
        self.assertEqual([c.segment_ids for c in chunks], [("t0",), ("t1",), ("t2",)])
        self.assertTrue(all(c.embedding_model == "fake-embedder" for c in chunks))
        self.assertEqual(len(chunks[0].embedding), FakeEmbedder.dim)
        self.assertEqual(self.errors, [])

    def test_indexing_runs_on_rag_worker_thread(self) -> None:
        rag = ThreadRecordingRAG()
        self.run_session(rag, [seg(i) for i in range(3)])
        self.assertEqual(rag.thread_names, {"context-qa-rag"})

    def test_restart_passes_restored_chunks(self) -> None:
        self.run_session(FakeRAG(), [seg(i) for i in range(3)])
        rag = FakeRAG()
        self.run_session(rag, [])
        self.assertEqual([c.chunk_id for c in rag.restored], ["chunk-00000", "chunk-00001", "chunk-00002"])
        self.assertEqual(self.errors, [])

    def test_stop_flushes_pending_buffer_then_stops(self) -> None:
        rag = FakeRAG(buffer_size=10)
        self.run_session(rag, [seg(i) for i in range(3)])
        self.assertEqual(rag.calls, ["start", "flush_pending", "stop"])
        with self.reopen() as store:
            chunks = store.load_chunks()
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].segment_ids, ("t0", "t1", "t2"))
        self.assertEqual(self.errors, [])

    def test_index_failure_is_reported_and_worker_continues(self) -> None:
        rag = FakeRAG(fail_on={"t1"})
        self.run_session(rag, [seg(i) for i in range(3)])
        self.assertEqual(self.codes(), ["rag_index_failed"])
        self.assertTrue(self.errors[0].recoverable)
        self.assertIn("t1", self.errors[0].message)
        with self.reopen() as store:
            self.assertEqual(store.count("text_chunks"), 2)

    def test_duplicate_transcripts_are_not_reindexed(self) -> None:
        rag = FakeRAG()
        self.run_session(rag, [seg(1)] * 5)
        self.assertEqual(rag.indexed, ["t1"])
        rag2 = FakeRAG()
        self.run_session(rag2, [seg(1), seg(2)])
        self.assertEqual(rag2.indexed, ["t2"])

    def test_embedding_model_mismatch_restarts_empty(self) -> None:
        self.run_session(FakeRAG(embedder=OtherEmbedder()), [seg(i) for i in range(2)])
        rag = FakeRAG()
        self.run_session(rag, [seg(5)])
        self.assertEqual(self.codes(), ["rag_restore_failed"])
        self.assertTrue(self.errors[0].recoverable)
        self.assertEqual(rag.restored, ())
        self.assertEqual(rag.calls, ["start", "start", "flush_pending", "stop"])
        self.assertEqual(rag.indexed, ["t5"])

    def test_flush_failure_is_reported_and_db_closed(self) -> None:
        rag = FlushFailingRAG(buffer_size=10)
        service = self.run_session(rag, [seg(0)])
        self.assertEqual(self.codes(), ["rag_flush_failed", "rag_stop_failed"])
        with self.assertRaises(sqlite3.ProgrammingError):
            service.store.count("transcripts")
        with self.reopen() as store:
            self.assertEqual(store.count("transcripts"), 1)

    def test_same_service_restarts_for_next_session(self) -> None:
        rag = FakeRAG()
        service = ContextQAService(rag=rag)
        self.services.append(service)
        for name, segs in (("a", [seg(0)]), ("b", [seg(1), seg(2)])):
            session_dir = self.session_dir / name
            session_dir.mkdir()
            queue: Queue = Queue()
            service.start(SID, str(session_dir), queue, lambda e: None, self.errors.append)
            for s in segs:
                queue.put(s)
            service.drain_and_stop()
            with ContextStore(SID, session_dir / "metadata.db") as store:
                self.assertEqual(store.count("text_chunks"), len(segs))
        self.assertEqual(rag.calls, ["start", "flush_pending", "stop"] * 2)
        self.assertEqual(self.errors, [])

    def test_without_rag_no_chunks(self) -> None:
        service = self.run_session(None, [seg(i) for i in range(3)])
        self.assertIsNone(service.rag)
        with self.reopen() as store:
            self.assertEqual(store.count("transcripts"), 3)
            self.assertEqual(store.count("text_chunks"), 0)
        self.assertEqual(self.errors, [])

    def test_fake_rag_search_filters_until_ms(self) -> None:
        rag = FakeRAG()
        rag.start(SID, ())
        rag.index_transcript(seg(1, "스택 프레임은 함수 호출 정보"))
        rag.index_transcript(seg(9, "스택 프레임 다시 설명"))
        hits = rag.search("스택 프레임이 뭐였지", top_k=5, until_ms=5000)
        self.assertEqual([h.segment_ids for h in hits], [("t1",)])
        self.assertEqual(rag.search("레지스터", top_k=5), ())


class HybridRAGIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from rag import HybridRAGIndex
        except ImportError as exc:
            self.skipTest(f"rag package unavailable: {exc}")
        self.HybridRAGIndex = HybridRAGIndex
        self._tmp = tempfile.TemporaryDirectory()
        self.session_dir = Path(self._tmp.name)
        self.errors: list[ModuleError] = []

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_session(self, segments) -> None:
        rag = self.HybridRAGIndex(embedder=FakeEmbedder())
        service = ContextQAService(rag=rag)
        queue: Queue = Queue()
        service.start(SID, str(self.session_dir), queue, lambda e: None, self.errors.append)
        for s in segments:
            queue.put(s)
        service.drain_and_stop()

    def test_hybrid_index_flush_and_restore(self) -> None:
        self.run_session([seg(i) for i in range(3)])
        self.assertEqual(self.errors, [])
        with ContextStore(SID, self.session_dir / "metadata.db") as store:
            chunks = store.load_chunks()
        self.assertTrue(chunks)
        self.assertEqual(
            sorted(s for c in chunks for s in c.segment_ids), ["t0", "t1", "t2"]
        )
        self.run_session([seg(1), seg(3)])
        self.assertEqual(self.errors, [])
        with ContextStore(SID, self.session_dir / "metadata.db") as store:
            covered = sorted(s for c in store.load_chunks() for s in c.segment_ids)
        self.assertEqual(covered, ["t0", "t1", "t2", "t3"])

    def test_frozen_cuda_inference_serializes_shared_models_but_cpu_encoder_can_overlap(self):
        for device in ("cpu", "cuda"):
            with self.subTest(embedding_device=device):
                ranked = threading.Event()
                release = threading.Event()
                second_started = threading.Event()
                second_encoded = threading.Event()
                embedder = FakeEmbedder()
                embedder.device = device
                encode = embedder.encode

                def encode_query(texts):
                    if texts == ["gradient second"]:
                        second_encoded.set()
                    return encode(texts)

                def score(query, texts):
                    if query == "gradient first":
                        ranked.set()
                        if not release.wait(3):
                            raise RuntimeError("test did not release the reranker")
                    return [1.] * len(texts)

                embedder.encode = encode_query
                reranker = Mock(device="cuda", actual_device="cuda", score=Mock(side_effect=score))
                index = self.HybridRAGIndex(embedder=embedder, reranker=reranker, chunking_mode="duration",
                                            max_chunk_ms=1)
                index.start(SID, ())
                chunks = index.index_transcript(seg(0, "gradient descent"))
                frozen = index.frozen_search_index(SID, chunks)

                def second_search():
                    second_started.set()
                    return frozen.search("gradient second", 1)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(frozen.search, "gradient first", 1)
                    try:
                        self.assertTrue(ranked.wait(2))
                        second = pool.submit(second_search)
                        self.assertTrue(second_started.wait(2))
                        self.assertEqual(second_encoded.wait(.2 if device == "cuda" else 2), device == "cpu")
                    finally:
                        release.set()
                    self.assertTrue(first.result(timeout=3))
                    self.assertTrue(second.result(timeout=3))
                self.assertEqual(reranker.score.call_count, 2)
                index.stop()

    @unittest.skipUnless(os.environ.get("CLUE_TEST_REAL_EMBEDDINGS") == "1", "opt-in local model test")
    def test_real_windowed_passages_are_encoded_only_at_ingest(self):
        from rag.embeddings import DEFAULT_EMBEDDING_REVISION, SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(local_files_only=True, revision=DEFAULT_EMBEDDING_REVISION)
        embedder.prepare()
        index = self.HybridRAGIndex(embedder=embedder, chunking_mode="duration", chunk_chars=2_000,
                                    max_chunk_ms=1)
        index.start(SID, ())
        query = "gradient descent"
        with patch.object(embedder._model, "encode", wraps=embedder._model.encode) as model_encode:
            long_chunk = index.index_transcript(seg(0, ("matrix derivative learning rate " * 24) + "gradient descent"))
            other = index.index_transcript(seg(1, "convergence and loss functions"))
            self.assertGreater(len(model_encode.call_args_list[0].args[0]), 1)
            self.assertEqual(model_encode.call_count, 2)

            frozen = index.frozen_search_index(SID, long_chunk + other)
            repeated = index.frozen_search_index(SID, long_chunk + other)
            self.assertIs(repeated._corpus, frozen._corpus)
            self.assertEqual(model_encode.call_count, 2)
            full_hits = frozen.search(query, 2, until_ms=1_900)
            text_hits = frozen.search(query, 2, until_ms=1_900)
            self.assertTrue(full_hits)
            self.assertEqual(full_hits, text_hits)
            self.assertEqual(full_hits, index.search(query, 2, until_ms=1_900))
            self.assertEqual([c.args[0] for c in model_encode.call_args_list[2:]], [[query]] * 3)

            incoming_text = "late gradient example"
            incoming = index.index_transcript(seg(2, incoming_text))
            expanded = index.frozen_search_index(SID, long_chunk + other + incoming)
            self.assertIn(incoming[0].chunk_id, {hit.chunk_id for hit in expanded.search(query, 3)})
            self.assertEqual(frozen.search(query, 3), full_hits)
            self.assertEqual([c.args[0] for c in model_encode.call_args_list[5:]],
                             [[incoming_text], [query], [query]])
        index.stop()


if __name__ == "__main__":
    unittest.main()
