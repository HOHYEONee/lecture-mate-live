"""Transactional run storage. This module also serves the offline session analyzer."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import sqlite3
from uuid import uuid4

from .dataset import Dataset, QIDS, TYPES, dumps
from .hovie import COMPARISON_BASIS, NOTE_READY, measured, preview_recorder

DB_NAME = "final_evaluation.db"
CONDITIONS = ("full", "recent_window", "a", "b", "c")
LABELS = dict(zip(CONDITIONS, ("Full (D)", "Recent-window Baseline", "A · Question Only",
                              "B · Text Context Only", "C · Visual Context Only")))
CONTEXT_COMPARISON = "Effectiveness of Multimodal Context Utilization"
SYSTEM_COMPARISON = "Comparative Performance Evaluation"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection(path: Path, *, read_only: bool = False):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10) if read_only else (
        sqlite3.connect(path, timeout=10)
    )
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            yield db
    finally:
        db.close()


class RunStore:
    def __init__(self, folder: Path) -> None:
        self.path = folder / DB_NAME

    @property
    def folder(self) -> Path:
        return self.path.parent

    def create(self, dataset: Dataset, settings: dict) -> None:
        if dataset.version is None or dataset.finalize() != dataset:
            raise ValueError("확정 데이터셋이 필요합니다.")
        with connection(self.path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS run (
                    run_id TEXT PRIMARY KEY, dataset TEXT NOT NULL, settings TEXT NOT NULL,
                    started_at TEXT NOT NULL, ended_at TEXT, status TEXT NOT NULL, message TEXT
                );
                CREATE TABLE IF NOT EXISTS questions (
                    question_id TEXT PRIMARY KEY, metadata TEXT NOT NULL, snapshot_id TEXT NOT NULL,
                    snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS submissions (
                    question_id TEXT PRIMARY KEY, metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conditions (
                    question_id TEXT REFERENCES questions NOT NULL, condition_id TEXT NOT NULL,
                    answer_id TEXT NOT NULL UNIQUE, position INTEGER NOT NULL, status TEXT NOT NULL,
                    scheduled_at TEXT, started_at TEXT, input TEXT, result TEXT,
                    PRIMARY KEY (question_id, condition_id)
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id TEXT PRIMARY KEY, answer_id TEXT REFERENCES conditions(answer_id) NOT NULL,
                    attempt_no INTEGER NOT NULL, record TEXT NOT NULL, UNIQUE(answer_id, attempt_no)
                );
                CREATE TABLE IF NOT EXISTS hovie (
                    question_id TEXT NOT NULL, variant TEXT NOT NULL,
                    answer_id TEXT NOT NULL UNIQUE, record TEXT NOT NULL,
                    PRIMARY KEY (question_id, variant)
                );
                CREATE TABLE IF NOT EXISTS diagnostics (
                    occurred_at TEXT NOT NULL, record TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS availability (
                    kind TEXT NOT NULL, item_id TEXT NOT NULL, record TEXT NOT NULL,
                    PRIMARY KEY (kind, item_id)
                );
            """)
            db.execute("INSERT INTO run VALUES (?, ?, ?, ?, NULL, 'running', NULL)",
                       (self.folder.name, dumps(dataset.payload()), dumps(settings), utc_now()))

    def finish(self, status: str, message: str | None = None) -> None:
        with connection(self.path) as db:
            db.execute("UPDATE run SET status=?, ended_at=?, message=? WHERE status='running'",
                       (status, utc_now(), message))

    def diagnostic(self, record: dict) -> None:
        with connection(self.path) as db:
            db.execute("INSERT INTO diagnostics VALUES (?, ?)", (utc_now(), dumps(record)))

    def save_availability(self, entries: tuple[dict, ...]) -> None:
        with connection(self.path) as db:
            db.executemany("INSERT OR IGNORE INTO availability VALUES (?, ?, ?)", (
                (entry["kind"], entry["id"], dumps(entry)) for entry in entries
            ))

    def save_submission(self, qid: str, metadata: dict) -> None:
        with connection(self.path) as db:
            db.execute("INSERT INTO submissions VALUES (?, ?)", (qid, dumps(metadata)))

    def add_question(self, qid: str, snapshot_id: str, metadata: dict, snapshot: dict, order: tuple) -> dict[str, str]:
        ids = {condition: uuid4().hex for condition in order}
        with connection(self.path) as db:
            db.execute("INSERT INTO questions VALUES (?, ?, ?, ?)",
                       (qid, dumps(metadata), snapshot_id, dumps(snapshot)))
            db.executemany(
                """INSERT INTO conditions (question_id, condition_id, answer_id, position, status)
                   VALUES (?, ?, ?, ?, 'waiting')""",
                [(qid, condition, ids[condition], index) for index, condition in enumerate(order, 1)],
            )
        return ids

    def save_schedule(self, schedule: list[tuple[str, str]]) -> None:
        with connection(self.path) as db:
            db.executemany("UPDATE conditions SET scheduled_at=? WHERE answer_id=?", schedule)

    def start_condition(self, answer_id: str, started_at: str) -> None:
        with connection(self.path) as db:
            db.execute("UPDATE conditions SET started_at=?, status='context' WHERE answer_id=? AND started_at IS NULL",
                       (started_at, answer_id))

    def save_input(self, answer_id: str, prompt: dict) -> None:
        encoded = dumps(prompt)
        with connection(self.path) as db:
            db.execute("UPDATE conditions SET input=?, status='generating' WHERE answer_id=? AND input IS NULL",
                       (encoded, answer_id))
            row = db.execute("SELECT input FROM conditions WHERE answer_id=?", (answer_id,)).fetchone()
            if row is None or row[0] != encoded:
                raise RuntimeError("재시도 입력이 최초 입력과 일치하지 않습니다.")

    def save_attempt(self, answer_id: str, number: int, record: dict) -> None:
        attempt_id = f"{answer_id}:{number}"
        encoded = dumps(record)
        with connection(self.path) as db:
            db.execute("""
                INSERT INTO attempts VALUES (?, ?, ?, ?)
                ON CONFLICT (attempt_id) DO UPDATE SET record=excluded.record
                WHERE json_extract(attempts.record, '$.state')='started'
            """, (attempt_id, answer_id, number, encoded))
            saved = db.execute("SELECT record FROM attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
            if saved is None or saved[0] != encoded:
                raise RuntimeError("저장된 시도 기록이 일치하지 않습니다.")

    def save_result(self, answer_id: str, result: dict, *, status: str) -> None:
        if status not in {"persisted", "saved", "failed"}:
            raise ValueError("invalid result status")
        encoded = dumps(result)
        with connection(self.path) as db:
            changed = db.execute(
                "UPDATE conditions SET status=?, result=? WHERE answer_id=? AND status!='saved'",
                (status, encoded, answer_id),
            ).rowcount
            if not changed:
                row = db.execute("SELECT result FROM conditions WHERE answer_id=?", (answer_id,)).fetchone()
                if row is None or row[0] != encoded:
                    raise RuntimeError("완료 답변은 덮어쓸 수 없습니다.")

    def saved_count(self, qid: str) -> int:
        with connection(self.path, read_only=True) as db:
            return db.execute("SELECT COUNT(*) FROM conditions WHERE question_id=? AND status='saved'", (qid,)).fetchone()[0]

    def save_hovie(self, qid: str, variant: str, answer: str, first_s: float | None, total_s: float | None,
                   wait_s: float | None, notes: str, failed: bool) -> None:
        if variant == NOTE_READY:
            self._save_manual_hovie(qid, answer, first_s, total_s, wait_s, notes, failed)
            return
        with connection(self.path) as db:
            dataset = Dataset.from_payload(json.loads(db.execute("SELECT dataset FROM run").fetchone()[0]))
            if qid not in QIDS or variant not in ("base_5s", "additional_30s"):
                raise ValueError("문항 또는 Hovie 평가 종류가 올바르지 않습니다.")
            question = dataset.questions[QIDS.index(qid)]
            if variant == "additional_30s" and question.question_type != TYPES[-1]:
                raise ValueError("30초 추가 평가는 최신 맥락 및 참조 대상 이해 문항에만 등록할 수 있습니다.")
            if (wait_s is None or any(v is not None and (not isfinite(v) or v < 0)
                                      for v in (first_s, total_s, wait_s))
                    or first_s is not None and total_s is not None and first_s > total_s
                    or not failed and (not answer.strip() or first_s is None or total_s is None)):
                raise ValueError("답변과 대기·응답시간을 확인하세요. 첫 응답 시간이 전체 응답 시간을 넘을 수 없습니다.")
            record = {
                "question": question.question, "question_type": question.question_type,
                "reference_time": question.reference_time, "trigger_condition": question.trigger_condition,
                "answer": answer, "first_response_s": first_s, "total_response_s": total_s,
                "question_wait_s": wait_s, "target_wait_s": 5 if variant == "base_5s" else 30,
                "notes": notes, "failed": failed, "usage": None, "api_cost_usd": None, "api_calls": None,
                "control_limitation": "Hovie 내부 맥락 갱신 및 요청 시 입력 고정 시점은 직접 제어할 수 없습니다.",
                "recorded_at": utc_now(),
            }
            db.execute("""
                INSERT INTO hovie VALUES (?, ?, ?, ?)
                ON CONFLICT (question_id, variant) DO UPDATE SET record=excluded.record
            """, (qid, variant, uuid4().hex, dumps(record)))

    @staticmethod
    def _hovie_note_ready_records(db):
        return {row["question_id"]: json.loads(row["record"]) for row in
                db.execute("SELECT question_id, record FROM hovie WHERE variant=?", (NOTE_READY,))}

    def _save_manual_hovie(self, qid, answer, first_s, total_s, wait_s, notes, failed) -> None:
        if qid not in QIDS:
            raise ValueError("문항 ID를 확인하세요.")
        if (type(failed) is not bool or not failed and not answer.strip()
                or first_s is not None and total_s is not None and first_s > total_s):
            raise ValueError("답변과 첫 응답·전체 응답시간을 확인하세요.")
        for duration in (first_s, total_s, wait_s):
            measured(duration)
        with connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            dataset = Dataset.from_payload(json.loads(db.execute("SELECT dataset FROM run").fetchone()[0]))
            question = dataset.questions[QIDS.index(qid)]
            previous = self._hovie_note_ready_records(db).get(qid)
            if previous and not previous.get("failed"):
                raise ValueError("저장 완료 답변이 있습니다.")
            record = {
                "question": question.question, "question_type": question.question_type,
                "reference_time": question.reference_time, "trigger_condition": question.trigger_condition,
                "answer": answer, "first_response_s": first_s, "total_response_s": total_s,
                "question_wait_s": wait_s, "target_wait_s": None, "notes": notes, "failed": failed,
                "usage": None, "api_cost_usd": None, "api_calls": None, "control_limitation": COMPARISON_BASIS,
                "is_followup": question.follow_up, "measurement_method": "manual", "recorded_at": utc_now(),
            }
            if previous:
                record["prior_records"] = [*previous.get("prior_records", ()),
                                           {key: value for key, value in previous.items() if key != "prior_records"}]
            self._write_note_ready(db, qid, record)

    @staticmethod
    def _write_note_ready(db, qid, record):
        db.execute("""
            INSERT INTO hovie VALUES (?, ?, ?, ?)
            ON CONFLICT (question_id, variant) DO UPDATE SET record=excluded.record
        """, (qid, NOTE_READY, uuid4().hex, dumps(record)))

    def import_hovie_recorder(self, payload, *, preview=False):
        with connection(self.path, read_only=preview) as db:
            db.execute("BEGIN" if preview else "BEGIN IMMEDIATE")
            dataset = Dataset.from_payload(json.loads(db.execute("SELECT dataset FROM run").fetchone()[0]))
            plan = preview_recorder(dataset, payload, self._hovie_note_ready_records(db))
            if not preview:
                if plan.errors:
                    raise ValueError(plan.text())
                for qid, record in plan.records.items():
                    self._write_note_ready(db, qid, {**record, "recorded_at": utc_now()})
            return plan


def read_run(folder: Path) -> dict:
    """Return stable answer IDs and original mappings for analysis and later scoring."""
    with connection(folder / DB_NAME, read_only=True) as db:
        db.execute("BEGIN")  # all tables use the same SQLite read snapshot
        run = unpack(db.execute("SELECT * FROM run").fetchone(), ("dataset", "settings"))
        questions = [unpack(row, ("metadata", "snapshot")) for row in db.execute(
            "SELECT * FROM questions ORDER BY question_id"
        )]
        submissions = [unpack(row, ("metadata",)) for row in db.execute("SELECT * FROM submissions ORDER BY question_id")]
        conditions = [unpack(row, ("input", "result")) for row in db.execute(
            "SELECT * FROM conditions ORDER BY question_id, position"
        )]
        hovie = [unpack(row, ("record",)) for row in db.execute("SELECT * FROM hovie ORDER BY question_id, variant")]
        attempts = [unpack(row, ("record",)) for row in db.execute("SELECT * FROM attempts ORDER BY answer_id, attempt_no")]
        diagnostics = [unpack(row, ("record",)) for row in db.execute("SELECT * FROM diagnostics ORDER BY rowid")]
        availability = [json.loads(row[0]) for row in db.execute("SELECT record FROM availability ORDER BY rowid")]
    return {"schema_version": 1, **run, "questions": questions, "conditions": conditions, "hovie": hovie,
            "attempts": attempts, "diagnostics": diagnostics, "availability": availability, "submissions": submissions}


def read_run_header(folder: Path) -> dict:
    with connection(folder / DB_NAME, read_only=True) as db:
        row = db.execute("SELECT started_at, status, dataset FROM run").fetchone()
        return unpack(row, ("dataset",))


def available_after_cutoff(snapshot: dict, availability: list[dict]) -> list[dict]:
    cutoff, submitted = snapshot["cutoff_ns"], snapshot["submitted_ns"]
    session_ms = snapshot["session_ns"] // 1_000_000
    return [
        row for row in availability if row["available_ns"] > cutoff and row["session_ms"] is not None
        and row["session_ms"] <= session_ms and (row["source_end_ms"] is None or row["source_end_ms"] <= session_ms)
        and (row["acquired_ns"] is None or row["acquired_ns"] <= submitted)
        and (row["kind"] != "submit_frame" or row["session_ms"] == session_ms)
    ]


def unpack(row: sqlite3.Row, fields: tuple[str, ...]) -> dict:
    item = dict(row)
    for field in fields:
        if item[field] is not None:
            item[field] = json.loads(item[field])
    return item
