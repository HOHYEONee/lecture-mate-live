from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from context_qa import ContextStore, FakeLLM, FakeRAG
from context_qa.llm import TextPart
from interface_spec.contracts import (
    AnswerResult,
    FrameDecision,
    FrameRecord,
    FrameSource,
    FrameType,
    QuestionRequest,
    TranscriptSegment,
)
from scripts.replay_session import (
    ReplayItem,
    filter_items,
    parse_range,
    replay_session,
    to_markdown,
)

SID = "sess-1"
QUESTION_MS = 600_000
FUTURE_TEXT = "미래에만 나오는 발화 디프컨볼루션"

TRANSCRIPTS = [
    (60_000, 70_000, "협업 필터링은 다른 유저의 평점을 본다"),
    (120_000, 130_000, "잠재 요인 모델은 유저와 아이템을 같은 공간에 놓는다"),
    (300_000, 310_000, "SVD는 행렬을 세 개로 분해한다"),
    (550_000, 560_000, "하이브리드 필터링은 두 방식을 섞는다"),
    (650_000, 660_000, FUTURE_TEXT),
]


def frame(seq: int, ms: int, source: FrameSource, decision: FrameDecision) -> FrameRecord:
    group = f"g{seq}" if source == FrameSource.PERIODIC else None
    return FrameRecord(SID, f"f{ms}_{seq:06d}", seq, ms, f"frames/f{ms}_{seq:06d}.jpg", FrameType.TEXT,
                       source, group, decision)


def build_session(root: Path) -> Path:
    session_dir = root / SID
    (session_dir / "frames").mkdir(parents=True)
    store = ContextStore(SID, session_dir / "metadata.db")
    try:
        events = []
        for i, ms in enumerate(range(30_000, 700_000, 60_000), 1):
            record = frame(i, ms, FrameSource.PERIODIC, FrameDecision.NEW_GROUP)
            (session_dir / record.image_path).write_bytes(b"jpg")
            events.append(record)
        for i, (start, end, text) in enumerate(TRANSCRIPTS):
            events.append(TranscriptSegment(SID, f"t{i}", start, end, text))
        store.add_events(events)
        start = frame(100, QUESTION_MS - 3000, FrameSource.QUESTION_START, FrameDecision.QUESTION_SNAPSHOT)
        submit = frame(101, QUESTION_MS, FrameSource.QUESTION_SUBMIT, FrameDecision.QUESTION_SNAPSHOT)
        for record in (start, submit):
            (session_dir / record.image_path).write_bytes(b"jpg")
        store.add_question(
            QuestionRequest(SID, "q1", "아까 잠재 요인 모델은 유저와 아이템을 어떻게 놓는다고 했어?",
                            QUESTION_MS - 3000, QUESTION_MS, start, submit),
            question_type="general",
        )
        rag = FakeRAG()
        rag.start(SID, ())
        for segment in store.transcripts_between(None, 10**9):
            store.add_chunks(rag.index_transcript(segment))
    finally:
        store.close()
    return session_dir


def fake_rag_factory(store: ContextStore, session_id: str):
    rag = FakeRAG()
    rag.start(session_id, store.load_chunks())
    return rag, ["fake_rag"]


def digest(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


class ReplaySessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.session_dir = build_session(Path(self._tmp.name))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_does_not_modify_original_db(self) -> None:
        before = digest(self.session_dir)
        report = replay_session(self.session_dir, rag_factory=fake_rag_factory,
                                asks=["SVD는 뭐야?"], ask_times=["09:00"])
        self.assertEqual(digest(self.session_dir), before)
        self.assertEqual(report["mode"], "dry-run")
        self.assertEqual(len(report["results"]), 2)

    def test_stored_question_is_reclassified_with_rag(self) -> None:
        report = replay_session(self.session_dir, rag_factory=fake_rag_factory,
                                expect=parse_range("02:00-02:10"))
        result = report["results"][0]
        self.assertEqual(result["original_type"], "general")
        self.assertEqual(result["type"], "past")
        self.assertTrue(result["rag_run"])
        self.assertEqual(result["t_star"], "02:05")
        self.assertEqual(result["frames"]["snapshots"], 2)
        self.assertEqual(result["expect"]["verdict"], "예")
        self.assertIn("잠재 요인", result["top_hit"]["text"])

    def test_no_transcript_after_question_time_reaches_prompt(self) -> None:
        llm = FakeLLM(text="답 <tag>1</tag>")
        report = replay_session(self.session_dir, rag_factory=fake_rag_factory, llm=llm,
                                asks=["아까 디프컨볼루션 발화 뭐였지?"], ask_times=["10:00"])
        texts = [p.text for r in llm.requests for p in r.parts if isinstance(p, TextPart)]
        self.assertTrue(texts)
        self.assertFalse(any(FUTURE_TEXT in t for t in texts))
        for result in report["results"]:
            self.assertEqual(result["future_segments"], 0)
            self.assertEqual(result["future_frames"], 0)
            self.assertEqual(result["llm"]["answer"], "답")
            self.assertEqual(result["llm"]["tag"], 1)

    def test_ask_uses_substitute_snapshot(self) -> None:
        report = replay_session(self.session_dir, rag_factory=fake_rag_factory, include_db=False,
                                asks=["지금 이 표 해석해줘"], ask_times=["05:00"])
        result = report["results"][0]
        self.assertEqual(result["submitted_ms"], 300_000)
        self.assertTrue(any(n.startswith("snapshot_substituted") for n in result["notes"]))
        self.assertEqual(result["frames"]["snapshots"], 1)
        self.assertEqual(result["index"], 2)
        self.assertIn("| 2 | 05:00 |", to_markdown(report))

    def test_recorded_missing_submit_snapshot_is_not_reconstructed(self) -> None:
        start = frame(102, QUESTION_MS - 3000, FrameSource.QUESTION_START, FrameDecision.QUESTION_SNAPSHOT)
        (self.session_dir / start.image_path).write_bytes(b"jpg")
        with ContextStore(SID, self.session_dir / "metadata.db") as store:
            store.add_question(QuestionRequest(SID, "q2", "이 표 설명해줘", QUESTION_MS - 3000,
                                               QUESTION_MS, start, None))
        llm = FakeLLM(text="답")
        result = replay_session(self.session_dir, rag_factory=fake_rag_factory,
                                only=["Q2"], llm=llm)["results"][0]
        self.assertEqual(result["frames"]["snapshots"], 1)
        self.assertIn("submit_snapshot_missing", result["notes"])
        self.assertFalse(any(note.startswith("snapshot_substituted") for note in result["notes"]))
        text = "\n".join(p.text for p in llm.requests[0].parts if isinstance(p, TextPart))
        self.assertIn("현재 화면 확인 불가", text)

    def test_replay_history_excludes_answers_completed_after_question(self) -> None:
        with ContextStore(SID, self.session_dir / "metadata.db") as store:
            store.add_answer(AnswerResult(SID, "q1", "이전 답변", 3, (), (), 1000, 8000))
        results = replay_session(self.session_dir, rag_factory=fake_rag_factory, include_db=False,
                                 asks=["설명해줘", "설명해줘"], ask_times=["10:05", "10:09"])["results"]
        self.assertEqual(results[0]["qa_ids"], ())
        self.assertEqual(results[1]["qa_ids"], ("q1",))

    def test_recent_window_database_cannot_be_replayed_with_full_strategy(self) -> None:
        with ContextStore(SID, self.session_dir / "metadata.db") as store:
            store.set_evaluation("recent_window", {})
        before = digest(self.session_dir)
        with self.assertRaisesRegex(ValueError, "Recent-window"):
            replay_session(self.session_dir, rag_factory=fake_rag_factory)
        self.assertEqual(digest(self.session_dir), before)

    def test_filter_items_by_number_and_text(self) -> None:
        items = [ReplayItem(i, text, 0, 0) for i, text in enumerate(("가나다", "총정리해줘", "라마바"), 1)]
        self.assertEqual([i.index for i in filter_items(items, ["Q3"])], [3])
        self.assertEqual([i.index for i in filter_items(items, ["1", "총정리"])], [1, 2])
        self.assertEqual(filter_items(items, []), items)

    def test_parse_range(self) -> None:
        self.assertEqual(parse_range("32:45-37:16"), (1_965_000, 2_236_000))
        with self.assertRaises(ValueError):
            parse_range("10:00-09:00")


if __name__ == "__main__":
    unittest.main()
