from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from final_evaluation.dataset import Dataset, atomic_json, dumps
from final_evaluation.hovie import NOTE_READY
from final_evaluation.storage import RunStore, connection, read_run
from test_scoring import fixture


def event(kind, offset):
    return {
        "id": uuid4().hex, "type": kind, "at_ms": 100_000 + offset * 1000,
        "clock_id": "browser", "method": "dom", "data": {},
    }


def payload_for(dataset, *indexes):
    results = []
    for index in indexes:
        q = dataset.questions[index]
        events = {name: event(name, sec) for sec, name in enumerate(("question_submit", "first_answer", "answer_complete"))}
        answer = f"{q.question_id} 응답입니다."
        events["question_submit"]["data"]["submitted_question"] = q.question
        events["answer_complete"]["data"]["answer"] = answer
        results.append({
            "condition": NOTE_READY, "question_id": q.question_id, "question": q.question,
            "question_type": q.question_type, "is_followup": q.follow_up,
            "note_refresh_required": not q.follow_up, "submitted_question": q.question,
            "answer": answer, "answer_markdown": None, "generation_failure": False, "outcome": "saved",
            "lecture_time_sec": 30, "measurement_method": "dom", "notes": "", "warnings": [],
            "events": events, "raw_events": list(events.values()), "attempt_id": uuid4().hex,
            "metrics": {"first_response_sec": 1, "complete_response_sec": 2},
        })
    return {
        "schema_version": 1, "format": "hovie_evaluation_recorder", "condition": NOTE_READY,
        "lecture_id": dataset.lecture_id, "dataset_version": dataset.version, "expected_questions": 15,
        "session_id": uuid4().hex, "recorder_version": "0.1.0",
        "settings": {"note_interval_sec": 30, "scene_selection": "every_scene_change", "playback_rate": 1,
                     "note_max_wait_sec": 120, "answer_max_wait_sec": 180},
        "results": results, "attempts": results,
    }


class RecorderImport(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder, run = fixture(Path(root.name))
        self.dataset = Dataset.from_payload(run["dataset"])
        self.store = RunStore(self.folder)

    def test_preview_and_invalid_rows_do_not_partially_write(self):
        good = payload_for(self.dataset, 0, 1)
        plan = self.store.import_hovie_recorder(good, preview=True)
        self.assertEqual((len(plan.records), len(plan.missing)), (2, 13))
        self.assertFalse(any(row["variant"] == NOTE_READY for row in read_run(self.folder)["hovie"]))
        for change, pattern in (
            ({"submitted_question": "다른 질문"}, "실제 전송"),
            ({"metrics": {"first_response_sec": -1}}, "유한한 수"),
            ({"metrics": {"first_response_sec": 4}}, "이벤트 시각"),
        ):
            with self.subTest(pattern=pattern):
                broken = deepcopy(good)
                broken["results"][1].update(change)
                self.assertFalse(self.store.import_hovie_recorder(broken, preview=True).can_import)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.store.import_hovie_recorder(broken)
        duplicate = deepcopy(good)
        duplicate["results"] = [duplicate["results"][0]] * 2
        with self.assertRaisesRegex(ValueError, "중복된 문항"):
            self.store.import_hovie_recorder(duplicate)
        with self.assertRaisesRegex(ValueError, "데이터셋 버전"):
            self.store.import_hovie_recorder({**good, "dataset_version": "old"})
        self.assertFalse(any(row["variant"] == NOTE_READY for row in read_run(self.folder)["hovie"]))

    def test_normal_answer_is_immutable_and_failed_manual_record_is_preserved(self):
        self.store.save_hovie("Q01", NOTE_READY, "", None, None, None, "기술 장애", True)
        good = payload_for(self.dataset, 0)
        self.store.import_hovie_recorder(good)
        records = read_run(self.folder)["hovie"]
        official = next(row for row in records if row["question_id"] == "Q01" and row["variant"] == NOTE_READY)
        self.assertEqual(official["record"]["prior_records"][0]["notes"], "기술 장애")
        self.assertEqual(self.store.import_hovie_recorder(good).unchanged, ("Q01",))
        with self.assertRaisesRegex(ValueError, "저장 완료"):
            self.store.import_hovie_recorder(payload_for(self.dataset, 0))
        with self.assertRaisesRegex(ValueError, "저장 완료"):
            self.store.save_hovie("Q01", NOTE_READY, "덮어 쓰기", None, None, None, "", False)
        self.assertEqual(read_run(self.folder)["hovie"], records)

    def test_results_tab_shows_preview_before_importing(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QPlainTextEdit
        from final_evaluation.results_ui import ResultsTab

        app = QApplication.instance() or QApplication([])
        source = self.folder.parent / "recorder.json"
        atomic_json(source, payload_for(self.dataset, 0, 1))
        snapshot = {"chunks": [], "cutoff_ns": 0, "submitted_ns": 0, "session_ns": 0}
        with connection(self.store.path) as db:
            db.execute("UPDATE questions SET snapshot=?", (dumps(snapshot),))

        def confirm_preview(dialog):
            text = dialog.findChild(QPlainTextEdit).toPlainText()
            self.assertIn("등록 가능 2 / 예상 15문항", text)
            self.assertIn("Q03", text)
            self.assertFalse(any(row["variant"] == NOTE_READY for row in read_run(self.folder)["hovie"]))
            return QDialog.DialogCode.Accepted

        tab = ResultsTab(self.folder.parent)
        try:
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")), \
                    patch.object(QDialog, "exec", new=confirm_preview), \
                    patch.object(QMessageBox, "information") as message:
                tab.hovie_import.click()
            self.assertIn("2문항", message.call_args.args[-1])
            self.assertIn("Hovie 노트 갱신 2/15", tab.status.text())
        finally:
            tab.close()
            app.processEvents()
