from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile
from zlib import compress, crc32

from final_evaluation.dataset import Dataset, QIDS, RUBRICS, TYPES, Question, dumps
from final_evaluation.hovie import NOTE_READY
from final_evaluation.scoring.claude import MAX_BATCH_SIZE, ClaudeScoring, PROMPT_HASH, PROMPT_VERSION, batch_upper_bounds
from final_evaluation.scoring.packages import (
    TEAM, Evidence, build_blind, digest, missing_hovie_additional, read_blind, write_blind, write_original,
)
from final_evaluation.scoring.store import HumanScoring, ScoringStore, components
from final_evaluation.storage import CONDITIONS, RunStore, connection, read_run

def png_chunk(kind, data):
    return pack(">I", len(data)) + kind + data + pack(">I", crc32(kind + data))


PIXEL = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
         + png_chunk(b"IDAT", compress(b"\x00\x19\x77\x51")) + png_chunk(b"IEND", b""))


def fixture(root, lecture=1, *, incomplete=False):
    folder = root / uuid4().hex
    (folder / "frames").mkdir(parents=True)
    dataset = replace(
        Dataset.draft(), lecture_id=f"L{lecture}", title=f"강의 {lecture}",
        questions=tuple(
            Question(qid, TYPES[(index - 3) % 6], "00:30", "교수자 설명 직후", f"{qid} 질문", index == 1,
                     "모범답안", (("오답", "부분 정답", "완전 정답"),) * 4)
            for index, qid in enumerate(QIDS)
        ),
    ).finalize()
    store = RunStore(folder)
    store.create(dataset, {"model": "TEST_MODEL_ID", "api_key": "PRIVATE_ENV_VALUE", "tokens": 7})
    (folder / "frames" / "shared.png").write_bytes(PIXEL)
    for index, question in enumerate(dataset.questions):
        qid = question.question_id
        ids = store.add_question(qid, uuid4().hex, {
            "run_id": folder.name, "lecture_id": dataset.lecture_id, "dataset_version": dataset.version,
            "question": question.question,
        }, {"submit_frame": {"image_path": "frames/shared.png"}}, CONDITIONS)
        for condition, aid in ids.items():
            if incomplete and qid == "Q01" and condition == "a":
                continue
            store.save_input(aid, {"parts": [{"image": "frames/shared.png"}], "private_context": "PRIVATE_CONTEXT"})
            store.save_result(aid, {"answer_id": aid, "condition_id": condition, "answer": f"본문 {uuid4().hex}",
                                    "first_response_ms": 42, "api_cost_usd": .12}, status="saved")
        if not incomplete or qid != "Q02":
            failed = qid == "Q01"
            store.save_hovie(qid, "base_5s", "" if failed else "외부 응답 원문",
                             None if failed else 1, None if failed else 2, 5, "", failed)
        if index == 2:
            store.save_hovie(qid, "additional_30s", "별도 측정 원문", 1, 2, 30, "", False)
    if not incomplete:
        store.finish("completed")
    return folder, read_run(folder)


def judge_output(judge, batch_id, ids=None):
    state = judge.state()
    batch = state["batches"][batch_id]
    output = {**judge._header(state, batch_id, batch), "results": []}
    for aid in batch["answer_ids"] if ids is None else ids:
        record = judge.records[aid]
        result = {"question_id": record["question_id"], "answer_id": aid, "status": "scored",
                  "reason": "근거 확인", "review_required": False,
                  "images_seen": record["common_evidence"]["images"]}
        if record["question_type"] == TYPES[2]:
            result.update(subscores={"relevance": 1, "validity": 2, "answer_correctness": 0}, total_score=3)
        else:
            result["score"] = 0
        output["results"].append(result)
    return output


class PackageTests(unittest.TestCase):
    def test_official_export_and_safe_import(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, run = fixture(root)
            owner = next(iter(TEAM))
            package = build_blind(run, owner, {"Q01": Evidence("같은 근거", (PIXEL,))})
            self.assertEqual(sum(len(q["answers"]) for q in package.questions), 91)
            self.assertEqual(len(package.questions[2]["answers"]), 7)
            self.assertEqual(package.manifest, build_blind(run, owner, {"Q01": Evidence("같은 근거", (PIXEL,))}).manifest)
            self.assertNotIn("TEST_MODEL_ID", dumps(package.manifest))
            self.assertTrue(all(set(answer) == {"answer_id", "answer"}
                                for q in package.questions for answer in q["answers"]))
            base_failure = next(h for h in run["hovie"] if h["question_id"] == "Q01")
            self.assertIn({"answer_id": base_failure["answer_id"], "answer": ""}, package.questions[0]["answers"])
            self.assertTrue(base_failure["record"]["failed"])
            original_order = [r["answer_id"] for r in run["conditions"] if r["question_id"] == "Q01"] + [
                base_failure["answer_id"]]
            self.assertNotEqual(original_order, [r["answer_id"] for r in package.questions[0]["answers"]])

            blind_path, original = root / "blind.zip", root / "original.zip"
            write_blind(blind_path, package)
            parsed = read_blind(blind_path)
            self.assertEqual(parsed.manifest, package.manifest)
            self.assertEqual(dict(parsed.assets), dict(package.assets))
            with ZipFile(blind_path) as archive:
                self.assertEqual(set(archive.namelist()), {"package.json", *package.assets})
                for term in ("condition_id", "first_response_ms", "api_cost_usd", "private_context",
                             "additional_30s", "TEST_MODEL_ID", "PRIVATE_ENV_VALUE"):
                    self.assertNotIn(term, archive.read("package.json").decode("utf-8"))

            with connection(folder / "metadata.db") as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA wal_autocheckpoint=0")
                db.execute("CREATE TABLE transcripts (session_id TEXT, segment_id TEXT, text TEXT)")
                db.execute("INSERT INTO transcripts VALUES (?, ?, ?)", (folder.name, "s1", "세션 전사"))
                db.commit()
                db.execute("INSERT INTO transcripts VALUES (?, ?, ?)", (folder.name, "s2", "미확정 전사"))
                write_original(original, folder, owner, {"Q01": Evidence("같은 근거", (PIXEL,))})
                db.rollback()
            with ZipFile(original) as archive:
                meta = json.loads(archive.read("package.json"))
                exported = json.loads(archive.read("evaluation.json"))
                self.assertEqual(meta["evaluation_hash"], digest(exported))
                self.assertEqual(meta["scoring_package"], package.identity)
                self.assertEqual(archive.read(next(iter(package.assets))), PIXEL)
                self.assertEqual(len(meta["answer_map"]), 91)
                mapping = {row["answer_id"]: row for row in meta["answer_map"]}
                self.assertIs(mapping[base_failure["answer_id"]]["generation_failed"], True)
                self.assertTrue(all(row["generation_failed"] is False for row in mapping.values()
                                    if row["answer_id"] != base_failure["answer_id"]))
                self.assertIn("session/collection.json", archive.namelist())
                collection = json.loads(archive.read("session/collection.json"))
                self.assertEqual([row["text"] for row in collection["tables"]["transcripts"]], ["세션 전사"])
                self.assertIn("session/frames/shared.png", archive.namelist())
                self.assertNotIn("PRIVATE_ENV_VALUE", dumps(exported))
                self.assertEqual(exported["settings"]["model"], "TEST_MODEL_ID")

            for entry in ("../unsafe.png", "launch.exe", "package.json"):
                tampered = root / "tampered.zip"
                with ZipFile(tampered, "w") as archive:
                    if entry == "package.json":
                        invalid = {**package.manifest, "schema_version": 999}
                        archive.writestr(entry, dumps(invalid))
                    else:
                        archive.writestr("package.json", dumps(package.manifest))
                        archive.writestr(entry, b"invalid")
                with self.assertRaises(ValueError):
                    read_blind(tampered)
            corrupted = root / "hash.zip"
            package.manifest["questions"][0]["answers"][0]["answer"] = "바뀐 답변"
            write_blind(corrupted, package)
            with self.assertRaisesRegex(ValueError, "해시"):
                read_blind(corrupted)

    def test_incomplete_raw_backup_and_official_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, run = fixture(root, incomplete=True)
            owner = next(iter(TEAM))
            with self.assertRaisesRegex(ValueError, r"(?s)Q01.+Q02"):
                build_blind(run, owner)
            write_original(root / "partial.zip", folder, owner)
            with ZipFile(root / "partial.zip") as archive:
                self.assertEqual(json.loads(archive.read("evaluation.json"))["status"], "running")
                manifest = json.loads(archive.read("package.json"))
                self.assertIsNone(manifest["scoring_package"])
                waiting = next(row for row in manifest["answer_map"]
                               if row["question_id"] == "Q01" and row["condition_id"] == "a")
                self.assertIsNone(waiting["generation_failed"])
            store = RunStore(folder)
            aid = waiting["answer_id"]
            store.save_attempt(aid, 1, {"state": "failed", "error_code": "timeout"})
            store.save_result(aid, {"answer_id": aid, "condition_id": "a", "answer": "", "error_code": "timeout"},
                              status="failed")
            write_original(root / "partial.zip", folder, owner)
            with ZipFile(root / "partial.zip") as archive:
                flagged = next(row for row in json.loads(archive.read("package.json"))["answer_map"]
                               if row["answer_id"] == aid)
                self.assertIs(flagged["generation_failed"], True)
            run["dataset"]["title"] = "버전 불일치"
            with self.assertRaises(ValueError):
                build_blind(run, owner)


class ScoringTests(unittest.TestCase):
    def test_claude_v2_exports_shared_information_and_distinct_questions_by_default(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, run = fixture(root)
            evidence = {"Q02": Evidence("공통 참고 자료", (PIXEL,))}
            package = build_blind(run, next(iter(TEAM)), evidence)
            judge = ClaudeScoring(ScoringStore(root / "grades.db"), package, model_name="Claude 합성")
            batches = judge.allocate()
            output = root / "claude.zip"
            judge.write_batches(output, batches)
            questions = {q["question_id"]: q for q in package.questions}
            sizes = []
            with ZipFile(output) as archive:
                self.assertEqual(sha256(archive.read("prompt.txt")).hexdigest(), PROMPT_HASH)
                for batch in batches:
                    request = json.loads(archive.read(f"{batch}/request.json"))
                    records = request["records"]
                    sizes.append(len(records))
                    self.assertEqual(len(records), len({row["question_id"] for row in records}))
                    self.assertEqual(request["result_header"]["prompt_version"], PROMPT_VERSION)
                    for row in records:
                        question = questions[row["question_id"]]
                        self.assertEqual(set(row), {"answer_id", "answer", "question_id", "question_type", "question",
                                                   "reference_time", "trigger_condition", "follow_up",
                                                   "expected_answer", "scoring_criteria", "common_evidence"})
                        for field in ("question_id", "question_type", "question", "reference_time",
                                      "trigger_condition", "follow_up", "expected_answer"):
                            self.assertEqual(row[field], question[field])
                        self.assertEqual(row["common_evidence"], question["evidence"])
                        indices = (1, 2, 3) if question["question_type"] == TYPES[2] else (0,)
                        self.assertEqual(set(row["scoring_criteria"]), {RUBRICS[i] for i in indices})
                        for index in indices:
                            self.assertEqual(row["scoring_criteria"][RUBRICS[index]],
                                             dict(zip(("0", "1", "2"), question["scoring_criteria"][index])))
                        for asset in row["common_evidence"]["images"]:
                            self.assertEqual(archive.read(f"{batch}/{asset}"), package.assets[asset])
            self.assertEqual(sorted(sizes), [1] + [MAX_BATCH_SIZE] * 6)
            self.assertEqual(batch_upper_bounds(judge.records.values(), MAX_BATCH_SIZE)[1], 1)
            with self.assertRaises(ValueError):
                judge.allocate(16, retry=True, reason="입력 오류")

    def test_legacy_claude_job_keeps_issued_prompt_and_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, run = fixture(root)
            package = build_blind(run, next(iter(TEAM)))
            store = ScoringStore(root / "grades.db")
            old_hash = "2c6ee2594d27abbc935daf74e12cc1773b87b5dae2d257619b460247ab3a7dd2"
            store.open_scoring(package, "llm", "claude", {
                "provider": "Anthropic", "model_name": "Claude 기존", "model_version": None,
                "settings": "", "notes": "", "lecture_title": package.manifest["lecture_title"],
                "prompt_version": "1", "prompt_hash": old_hash,
                "batches": {}, "results": {}, "history": [], "imports": [],
            })
            judge = ClaudeScoring(store, package)
            batch = judge.allocate(1)[0]
            response = judge_output(judge, batch)
            judge.import_response(dumps(response))
            first_result = judge.state()["results"]
            resumed = ClaudeScoring(store, package)
            self.assertEqual(resumed.state()["results"], first_result)
            with self.assertRaisesRegex(ValueError, "모델"):
                ClaudeScoring(store, package, model_name="Claude 변경")
            output = root / "legacy.zip"
            resumed.write_batches(output, (batch,))
            with ZipFile(output) as archive:
                self.assertEqual(sha256(archive.read("prompt.txt")).hexdigest(), old_hash)
                request = json.loads(archive.read(f"{batch}/request.json"))
                self.assertEqual(request["result_header"]["prompt_version"], "1")
                record = request["records"][0]
                self.assertNotIn("reference_time", record)
                self.assertTrue(all(isinstance(levels, list) for levels in record["scoring_criteria"].values()))
            resumed.finalize()
            self.assertEqual(resumed.export()["results"], first_result)

    def test_human_resume_profile_isolation_partial_points_and_finalize_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, run = fixture(root)
            owner, reviewer, other = tuple(TEAM)[:3]
            package = build_blind(run, owner)
            path = root / "grades.db"
            store = ScoringStore(path)
            with self.assertRaisesRegex(ValueError, "강의 담당자"):
                HumanScoring(store, package, owner, bind_profile=True)
            human = HumanScoring(store, package, reviewer, bind_profile=True)
            layout = human.state()["orders"]
            first = layout["Q01"][0]
            human.rate("Q01", first, score_key="score", score=0, note="실제 0점")
            with self.assertRaises(ValueError):
                human.move(1)
            resumed = HumanScoring(ScoringStore(path), package, reviewer, bind_profile=True)
            self.assertEqual(human.scoring_id, resumed.scoring_id)
            self.assertEqual(resumed.state()["orders"], layout)
            self.assertEqual(resumed.state()["ratings"][first]["total_score"], 0)
            self.assertEqual(resumed.state()["ratings"][first]["note"], "실제 0점")
            with self.assertRaisesRegex(ValueError, "다른 평가자"):
                HumanScoring(store, package, other, bind_profile=True)
            changed = build_blind(run, owner, {"Q01": Evidence("나중에 추가된 근거")})
            with self.assertRaisesRegex(ValueError, "최초"):
                HumanScoring(store, changed, reviewer)
            self.assertFalse(store.list_scoring("human", other))
            for aid in layout["Q01"]:
                resumed.rate("Q01", aid, score_key="score", score=1)
            resumed.move(1)
            resumed.move(-1)
            resumed.rate("Q01", first, score_key="score", score=2)
            self.assertEqual(resumed.state()["ratings"][first]["total_score"], 2)
            with self.assertRaisesRegex(ValueError, "모든 채점"):
                resumed.finalize()

    def test_claude_retry_validation_and_partial_finalization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, run = fixture(root)
            package = build_blind(run, next(iter(TEAM)), {"Q01": Evidence("공통 그림", (PIXEL,))})
            store = ScoringStore(root / "grades.db")
            judge = ClaudeScoring(store, package, model_name="Claude 합성", model_version="fixture-v1")
            batch_ids = judge.allocate(8)
            state = judge.state()
            self.assertEqual(state["prompt_hash"], PROMPT_HASH)
            batch = next(b for b in batch_ids if any(judge.records[aid]["question_id"] == "Q01"
                         for aid in state["batches"][b]["answer_ids"]))
            response = judge_output(judge, batch)
            first = next(row for row in response["results"] if row["question_id"] == "Q01")
            first["images_seen"] = []
            with self.assertRaisesRegex(ValueError, "근거 이미지"):
                judge.import_response(dumps(response))
            first.update(status="unscorable", score=None, review_required=True)
            output = root / "claude.zip"
            judge.write_batches(output, (batch,))
            with ZipFile(output) as archive:
                request = json.loads(archive.read(f"{batch}/request.json"))
                self.assertEqual(request["result_header"]["prompt_hash"], PROMPT_HASH)
                self.assertTrue(any(name.endswith(".png") for name in archive.namelist()))
                self.assertNotIn("owner_id", dumps(request))
                self.assertNotIn("PRIVATE_CONTEXT", dumps(request))

            bad = json.loads(dumps(response))
            bad["model_name"] = "변경된 모델"
            with self.assertRaisesRegex(ValueError, "모델"):
                judge.import_response(dumps(bad))
            bad = json.loads(dumps(response))
            bad["results"][0]["question_id"] = "Q99"
            with self.assertRaisesRegex(ValueError, "문항"):
                judge.import_response(dumps(bad))
            bad = json.loads(dumps(response))
            bad["results"][0]["answer_id"] = uuid4().hex
            with self.assertRaisesRegex(ValueError, "답변 ID"):
                judge.import_response(dumps(bad))
            scored = next(row for row in response["results"] if row["status"] == "scored")
            bad = {**response, "results": [scored, scored]}
            with self.assertRaisesRegex(ValueError, "중복"):
                judge.import_response(dumps(bad))
            generated_batch, generated_id = next(
                (b, aid) for b in batch_ids for aid in state["batches"][b]["answer_ids"]
                if judge.records[aid]["question_type"] == TYPES[2]
            )
            bad = judge_output(judge, generated_batch, [generated_id])
            bad["results"][0]["total_score"] = 6
            with self.assertRaisesRegex(ValueError, "합계"):
                judge.import_response(dumps(bad))
            self.assertEqual(judge.import_response(dumps(response).encode()), len(response["results"]))
            self.assertEqual(judge.import_response(dumps(response)), 0)
            retry = judge.allocate(7, retry=True, reason="필수 첨부 누락, 나머지 발행 묶음 미응답")
            new_state = judge.state()
            self.assertNotIn(scored["answer_id"], [aid for b in retry for aid in new_state["batches"][b]["answer_ids"]])
            aid = first["answer_id"]
            repeated = next(b for b in retry if aid in new_state["batches"][b]["answer_ids"])
            judge.import_response(dumps(judge_output(judge, repeated, [aid])),
                                  evaluated_at="2026-12-08T21:00:00+09:00")
            grade = judge.state()
            self.assertEqual([r["status"] for r in grade["history"] if r["answer_id"] == aid], ["unscorable", "scored"])
            another_batch = next(batch_id for batch_id in batch_ids if batch_id != batch)
            reply = judge_output(judge, another_batch, new_state["batches"][another_batch]["answer_ids"][:1])
            row = reply["results"][0]
            row.pop("subscores", None)
            row.pop("total_score", None)
            row.update(status="technical_error", score=None, review_required=True)
            judge.import_response(dumps(reply))
            self.assertEqual(judge.progress(judge.state())["technical_errors"], 1)
            self.assertIsNone(judge.state()["results"][row["answer_id"]]["total_score"])
            fresh = ClaudeScoring(ScoringStore(store.path), package)
            self.assertEqual(fresh.scoring_id, judge.scoring_id)
            fresh.finalize()
            self.assertEqual(fresh.export()["status"], "finalized_with_gaps")
            with self.assertRaisesRegex(ValueError, "읽기 전용"):
                fresh.import_response(dumps(response))

    def test_four_lectures_match_1080_basic_scores_and_additional_answers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            team = tuple(TEAM)
            basic_human = basic_claude = extras = 0
            for lecture, owner in enumerate(team):
                folder, run = fixture(root, lecture + 1)
                package = build_blind(run, owner)
                archive_path = root / f"blind-{lecture}.zip"
                write_blind(archive_path, package)
                package = read_blind(archive_path)
                original_path = root / f"original-{lecture}.zip"
                write_original(original_path, folder, owner)
                with ZipFile(original_path) as archive:
                    source = {row["answer_id"]: row for row in json.loads(archive.read("package.json"))["answer_map"]}
                self.assertEqual(len(source), 91)
                assignments = (team[(lecture + 1) % 4], team[(lecture + 2) % 4])
                store = ScoringStore(root / f"run-{lecture}.db")
                orders = []
                for reviewer in assignments:
                    grader = HumanScoring(store, package, reviewer)
                    layout = grader.state()["orders"]
                    orders.append(layout)
                    for index, q in enumerate(package.questions):
                        qid = q["question_id"]
                        for aid in layout[qid]:
                            for key in components(q):
                                grader.rate(qid, aid, score_key=key, score=(index + lecture) % 3)
                        if index < 14:
                            grader.move(1)
                    grader.finalize()
                    result = grader.export()
                    json.loads(dumps(result))
                    self.assertEqual(set(source), {row["answer_id"] for row in result["scores"]})
                    for row in result["scores"]:
                        self.assertEqual(row["question_id"], source[row["answer_id"]]["question_id"])
                        if source[row["answer_id"]].get("variant") == "additional_30s":
                            extras += 1
                        else:
                            basic_human += 1
                    with self.assertRaisesRegex(ValueError, "읽기 전용"):
                        grader.rate("Q15", layout["Q15"][0], score_key="score", score=0)
                self.assertNotEqual(orders[0], orders[1])
                self.assertNotEqual(orders[0]["Q01"], orders[0]["Q02"])

                judge = ClaudeScoring(store, package, model_name="Claude 합성")
                batches = judge.allocate(6)
                published = set()
                for batch_id in batches:
                    response = judge_output(judge, batch_id)
                    self.assertEqual(len(response["results"]), len({row["question_id"] for row in response["results"]}))
                    ids = {row["answer_id"] for row in response["results"]}
                    self.assertTrue(published.isdisjoint(ids))
                    published.update(ids)
                    judge.import_response(dumps(response))
                judge.finalize()
                judged = judge.export()
                self.assertEqual(judged["status"], "complete")
                self.assertEqual(set(source), set(judged["results"]))
                for aid, row in judged["results"].items():
                    self.assertEqual(row["question_id"], source[aid]["question_id"])
                    if source[aid].get("variant") == "additional_30s":
                        extras += 1
                    else:
                        basic_claude += 1
            self.assertEqual((basic_human, basic_claude, extras), (720, 360, 12))


class ScoringUITests(unittest.TestCase):
    def test_official_export_uses_note_ready_answers_with_no_legacy_warning(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
        from final_evaluation.scoring.claude_ui import ClaudePanel
        from final_evaluation.scoring.package_ui import PackageDialog

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, run = fixture(root)
            self.assertEqual(missing_hovie_additional(run), ("Q09", "Q15"))
            RunStore(folder).save_hovie("Q09", "additional_30s", "", None, None, 30, "실측 실패", True)
            run = read_run(folder)
            self.assertEqual(missing_hovie_additional(run), ("Q15",))
            dialog = PackageDialog(folder, root, run)
            dialog.owner.setCurrentIndex(1)
            with patch.object(dialog, "_failure") as failure:
                dialog._export(blind=True)
            self.assertIn("Hovie 노트 갱신", str(failure.call_args.args[0]))
            store = RunStore(folder)
            for qid in QIDS:
                store.save_hovie(qid, NOTE_READY, "노트 갱신 답변", 1, 2, None, "", False)
            for is_blind, name in ((True, "blind.zip"), (False, "original.zip")):
                output = root / name
                with patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok) as warning, \
                        patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
                    dialog._export(blind=is_blind)
                warning.assert_not_called()
                self.assertTrue(output.is_file())
            package = read_blind(root / "blind.zip")
            self.assertEqual({len(q["answers"]) for q in package.questions}, {6})
            self.assertNotIn("hovie_note_ready", dumps(package.manifest))
            panel = ClaudePanel(root)
            self.assertEqual((panel.size.minimum(), panel.size.value(), panel.size.maximum()), (1, 15, 15))
            panel.close()
            app.processEvents()

    def test_offline_entry_point_and_six_card_scoring(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from final_evaluation.scoring.package_ui import load_image
        from final_evaluation.scoring.ui import HumanScoringPanel

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, run = fixture(root)
            owner, reviewer = tuple(TEAM)[:2]
            panel = HumanScoringPanel(root)
            panel.evaluator.setCurrentIndex(panel.evaluator.findData(reviewer))
            common = load_image(folder / "frames" / "shared.png")
            panel._open_package(build_blind(run, owner, {"Q01": Evidence("근거", (common,))}))
            panel.show()
            app.processEvents()
            self.assertEqual(len(panel.cards), 6)
            self.assertFalse(panel.next.isEnabled())
            for card in panel.cards:
                card.groups["score"].button(0).click()
            self.assertTrue(panel.next.isEnabled())
            panel.next.click()
            self.assertIn("Q02", panel.status.text())
            for card in panel.cards:
                card.groups["score"].button(1).click()
            panel.next.click()
            self.assertEqual(len(panel.cards), 7)
            self.assertTrue(all("Hovie" not in card.title() for card in panel.cards))
            panel.close()
            offline_code = """
import importlib.abc, sys
class Offline(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'rag','openai','cv2','torch','dotenv','audio_processing','frame_processing'}:
            raise ImportError(fullname)
sys.meta_path.insert(0, Offline())
from PySide6.QtWidgets import QApplication
from final_evaluation.__main__ import main
def check(self):
    assert any(w.isVisible() for w in self.topLevelWidgets())
    return 0
QApplication.exec = check
raise SystemExit(main([sys.argv[1], '--data-dir', sys.argv[2]]))
"""
            for mode in ("--scoring", "--claude"):
                result = subprocess.run([sys.executable, "-c", offline_code, mode, tmp], capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
