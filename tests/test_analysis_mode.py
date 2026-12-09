from dataclasses import replace
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from uuid import NAMESPACE_URL, uuid4, uuid5
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from final_evaluation.analysis_mode.charts import catalogue, sample_caption
from final_evaluation.analysis_mode.execution_settings import audit_execution
from final_evaluation.analysis_mode.inputs import PROMPTS
from final_evaluation.analysis_mode.metrics import (
    Filters, agreement, analyze, bootstrap, distribution, matched, quality,
)
from final_evaluation.analysis_mode.reports import checksum, export_bundle
from final_evaluation.analysis_mode.resources import frame_record, latency, tokens
from final_evaluation.analysis_mode.store import AnalysisStore, Lecture
from final_evaluation.analysis_mode.xlsx import MAIN, TRUNCATED, write_xlsx
from final_evaluation.dataset import Dataset, QIDS, TYPES, Question, atomic_json, dumps
from final_evaluation.hovie import NOTE_READY
from final_evaluation.scoring.claude import ClaudeScoring
from final_evaluation.scoring.packages import (
    ORIGINAL, TEAM, Evidence, build_blind, digest, read_blind, write_blind, write_original,
)
from final_evaluation.scoring.store import HumanScoring, ScoringStore, components
from final_evaluation.storage import CONDITIONS, RunStore, read_run
from test_scoring import PIXEL, fixture, judge_output


ISODATE = "2026-01-05T10:00:00+00:00"
AUTHOR, TRANSLATOR, REVIEWER, LEADER = TEAM
TARGETS = {"full": 2, "recent_window": 1, "a": 0, "b": 1, "c": 1, "base_5s": 2, "additional_30s": 2, NOTE_READY: 2}


def run_settings(index=0, *, mock=False):
    return {
        "llm": {"provider": "FakeLLM" if mock else "OpenAIClient", "model": "fake-llm" if mock else "example-model",
                "reasoning_effort": None, "image_detail": "auto", "max_output_tokens": None, "timeout_s": 30},
        "mock": mock, "code_revision": "a" * 40, "source_sha256": "b" * 64,
        "capture_fps": 1, "capture_resolution": [1120, 630], "preprocess_s": 5, "launch_interval_s": 1,
        "automatic_retries": 2, "max_frames": 12, "transcript_window_ms": 600_000,
        "capture": {"ssim_group_threshold": .8, "ssim_representative_threshold": .9, "ssim_max_side": 960,
                    "interval_s": 1, "jpeg_quality": 85, "backend": "FixedRegionCapture",
                    "classifier": {"device": f"gpu:{index}", "model": "PP-DocLayout_plus-L"}},
        "rag_configured": True, "rag": {"embedding_model": "embedding", "reranker_model": "reranker",
                                       "chunking_mode": "windowed"},
        "audio": {"enabled": True, "backend": "WasapiLoopbackSource", "transcriber": "FasterWhisperTranscriber",
                  "device": "cpu" if index else "cuda", "compute_type": "int8" if index else "float16",
                  "model": "C:/CLUE/models/large-v3-turbo" if not index else "D:/Group/CLUE/models/large-v3-turbo",
                  "language": "ko", "period_s": 5, "overlap_s": 1},
        "cpu": f"CPU {index}", "hardware": {"nvidia": [{"name": f"GPU {index}"}]},
    }


def synthetic_run(folder, index, *, gaps=False, note_ready=False):
    folder.mkdir(parents=True)
    dataset = replace(
        Dataset.draft(), lecture_id=f"SYNTH-{index + 1:02}", title=f"합성 테스트 강의 {index + 1}",
        questions=tuple(Question(
            qid, TYPES[(index * 15 + offset) % 6], "00:30", "합성 설명 직후", f"{qid} 합성 질문", False,
            "합성 모범답안", (("오답", "부분 정답", "완전 정답"),) * 4,
        ) for offset, qid in enumerate(QIDS)),
    ).finalize()
    store = RunStore(folder)
    store.create(dataset, run_settings(index, mock=True))
    for i, question in enumerate(dataset.questions):
        qid = question.question_id
        meta = {"run_id": folder.name, "lecture_id": dataset.lecture_id, "dataset_version": dataset.version,
                "question": question.question, "submitted_at": ISODATE}
        snapshot = {"frames": [], "raw": [], "submit_frame": None, "storage_metrics": {
            "full": {"policy": "SSIM representatives", "captured_count": (i + 1) * 10,
                     "stored_count": (i + 1) * 4, "bytes": 100 * (i + 1)},
            "recent_window": {"policy": "FIFO", "captured_count": (i + 1) * 10, "stored_count": min((i + 1) * 10, 30),
                              "bytes": 130 * min(i + 1, 3), "cumulative_write_count": (i + 1) * 10,
                              "cumulative_written_bytes": (i + 1) * 1300},
        }}
        store.save_submission(qid, meta)
        ids = store.add_question(qid, uuid4().hex, meta, snapshot, CONDITIONS)
        for condition, aid in ids.items():
            store.start_condition(aid, ISODATE)
            store.save_input(aid, {"parts": [{"text": "합성 입력"}]})
            retried = gaps and index == 0 and qid == "Q01" and condition == "full"
            if retried:
                store.save_attempt(aid, 1, {"state": "failed", "api_attempt": True, "api_ms": 900,
                                            "error_code": "rate_limit_exceeded", "api_cost_usd": .012})
            store.save_attempt(aid, 2 if retried else 1, {"state": "success", "api_attempt": True, "api_ms": 500,
                                                         "api_cost_usd": .01, "response_model": "synthetic"})
            missing = gaps and qid == "Q02" and condition == "recent_window"
            store.save_result(aid, {
                "answer_id": aid, "condition_id": condition, "answer": "=1+9 합성 원문" if qid == "Q01" else "합성 원문",
                "first_response_ms": None if missing else 500 + i * 100,
                "total_response_ms": 1000 + i * 100, "context_ms": 200, "snapshot_to_schedule_ms": 80,
                "first_text_at": "2026-01-05T10:00:05.500+00:00", "generated_at": "2026-01-05T10:00:06+00:00",
                "started_at": "2026-01-05T10:00:05+00:00", "pricing_source": "synthetic",
                "api_calls": 2 if retried else 1, "usage": {"input_tokens": 50 if condition == "full" else 100,
                         "output_tokens": 25, "cached_input_tokens": 5, "reasoning_tokens": 5},
                "api_cost_usd": None if missing else .022 if retried else .01,
            }, status="saved")
        failed = (gaps and index == 0 and qid in ("Q01", "Q03"))
        store.save_hovie(qid, NOTE_READY if note_ready else "base_5s", "" if failed else "합성 외부 답변",
                         None if failed else 3, None if failed else 5, 5, "합성 표본", failed)
        if not note_ready and question.question_type == TYPES[-1] and not (gaps and index == 0 and qid == "Q06"):
            store.save_hovie(qid, "additional_30s", "합성 별도 답변", 2, 3, 30, "합성 추가", False)
    store.finish("completed")
    return read_run(folder)


def repack_settings(path, target, settings):
    """Keep the answers and the blind identity intact while changing STEP 1 settings."""
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    run = json.loads(files["evaluation.json"])
    manifest = json.loads(files["package.json"])
    run["settings"] = settings
    manifest["evaluation_hash"] = digest(run)
    value = (f"{ORIGINAL}/{manifest['owner_id']}/{manifest['evaluation_hash']}/{digest(None)}/"
             f"{digest(manifest['scoring_package'])}/{digest(manifest['answer_map'])}")
    manifest["package_id"] = uuid5(NAMESPACE_URL, value).hex
    with ZipFile(target, "w") as archive:
        for name, content in {**files, "package.json": dumps(manifest), "evaluation.json": dumps(run)}.items():
            archive.writestr(name, content)


def supply(root, *, gaps=False, note_ready=False):
    inputs = root / "inputs"
    inputs.mkdir()
    graders = list(TEAM)
    mapped = {}
    for index, owner in enumerate(graders):
        folder = root / uuid4().hex
        run = synthetic_run(folder, index, gaps=gaps, note_ready=note_ready)
        shared = {"Q01": Evidence("공통 근거", (PIXEL,))}
        write_original(inputs / f"leader{index}.zip", folder, owner, shared)
        blind_path = root / f"blind{index}.zip"
        write_blind(blind_path, build_blind(run, owner, shared))
        package = read_blind(blind_path)
        lookup = {r["answer_id"]: r["condition_id"] for r in run["conditions"]}
        lookup.update({r["answer_id"]: r["variant"] for r in run["hovie"]})
        mapped.update(lookup)
        scoring = ScoringStore(root / f"scoring{index}.db")
        for rater, shift in enumerate((1, 2)):
            human = HumanScoring(scoring, package, graders[(index + shift) % 4])
            for number, q in enumerate(package.questions):
                for answer in q["answers"]:
                    aid = answer["answer_id"]
                    cond = lookup[aid]
                    score = TARGETS[cond]
                    keys = components(q)
                    values = [score] if keys == ("score",) else [score, 2, 1]
                    if rater and index == 0:
                        if q["question_id"] == "Q01" and cond == "a":
                            values = [1]
                        if q["question_id"] == "Q03" and cond == "b":
                            values = [2, 1, 1]
                    for key, val in zip(keys, values):
                        human.rate(q["question_id"], aid, score_key=key, score=val, note="합성 독립 채점")
                if number + 1 < len(package.questions):
                    human.move(1)
            human.finalize()
            atomic_json(inputs / f"human{index}-{rater}.json", human.export())
        judge = ClaudeScoring(scoring, package, model_name="Synthetic Claude" if index < 3 or not gaps else "Synthetic Alternate")
        if gaps and index == 0:
            with judge._update() as state:
                state.update(prompt_version="1", prompt_hash=PROMPTS["1"])
            judge = ClaudeScoring(scoring, package, model_name="Synthetic Claude")
        for batch in judge.allocate():
            response = judge_output(judge, batch)
            kept = []
            for row in response["results"]:
                cond = lookup[row["answer_id"]]
                if gaps and index == 0 and row["question_id"] == "Q01":
                    if cond == "a":
                        continue
                    if cond in ("b", "c"):
                        row.update(status="unscorable" if cond == "b" else "technical_error", score=None,
                                   review_required=True, reason="합성 예외", images_seen=[] if cond == "b" else row["images_seen"])
                        kept.append(row)
                        continue
                if "score" in row:
                    row["score"] = TARGETS[cond]
                else:
                    row["subscores"]["relevance"] = TARGETS[cond]
                    row["subscores"]["answer_correctness"] = 1
                    row["total_score"] = sum(row["subscores"].values())
                kept.append(row)
            if kept:
                response["results"] = kept
                judge.import_response(dumps(response))
        judge.finalize()
        atomic_json(inputs / f"judge{index}.json", judge.export())
    return inputs, mapped


class Calculations(unittest.TestCase):
    def test_execution_settings_compare_protocol_but_allow_hardware(self):
        first, second = run_settings(), run_settings(1)
        lectures = {k: Lecture({"run": {"settings": values}}, k) for k, values in (("L01", first), ("L02", second))}
        checked = audit_execution(lectures)
        self.assertEqual(checked.issues, [])
        self.assertEqual([row["audio.device"] for row in checked.environments], ["cuda", "cpu"])
        unavailable = [row for row in checked.settings if row["setting"] == "rag.rrf_k"]
        self.assertEqual([(row["value"], row["comparison"]) for row in unavailable], [(None, "N/A")] * 2)
        second["llm"].update(model="different-model", max_output_tokens=256)
        second["capture"]["ssim_group_threshold"] = .75
        second["rag"]["embedding_model"] = "other-embedding"
        second["audio"]["model"] = "other-whisper"
        second.update(code_revision="c" * 40, source_sha256="d" * 64, max_frames=8, launch_interval_s=2,
                      preprocess_s=4, automatic_retries=1)
        actual = audit_execution(lectures)
        self.assertEqual(actual.ineligible_lectures, {"L01", "L02"})
        mismatch = {row["setting"] for row in actual.settings if row["comparison"] == "불일치"}
        self.assertEqual(mismatch, {
            "llm.model", "llm.max_output_tokens", "capture.ssim_group_threshold", "rag.embedding_model",
            "audio.model", "code_revision", "source_sha256", "max_frames", "launch_interval_s", "preprocess_s",
            "automatic_retries",
        })
        self.assertTrue(all("L01=" in issue and "L02=" in issue for issue in actual.issues))

    def test_api_provenance_requires_saved_real_flag_and_rejects_contradictory_fake_provider(self):
        for settings in (run_settings(mock=True), {**run_settings(mock=True), "mock": False},
                         {**run_settings(), "llm": {"provider": "OpenAIClient", "model": "fake-llm"}},
                         {k: v for k, v in run_settings().items() if k != "mock"}):
            with self.subTest(settings=settings):
                lectures = {"L01": Lecture({"run": {"settings": settings}}, "L01")}
                self.assertEqual(audit_execution(lectures).ineligible_lectures, {"L01"})
                self.assertEqual(audit_execution(lectures, synthetic=True).issues, [])

    def test_official_evaluation_rejects_mixing_old_and_new_capture_resolutions(self):
        old = {**run_settings(), "capture_resolution": [1280, 720],
               "capture_region": {"left": 0, "top": 100, "width": 1280, "height": 720}}
        current = {**run_settings(), "capture_region": {"left": 300, "top": 0, "width": 1120, "height": 630}}
        lectures = {key: Lecture({"run": {"settings": settings}}, key)
                    for key, settings in (("L01", old), ("L02", current))}
        result = audit_execution(lectures)
        self.assertEqual(result.ineligible_lectures, {"L01"})
        self.assertEqual({row["setting"] for row in result.settings if row["comparison"] == "불일치"},
                         {"capture_resolution", "capture_region.width", "capture_region.height"})
        self.assertTrue(any("L01=[1280,720]" in issue and "기준 [1120,630]" in issue for issue in result.issues))
        self.assertEqual(old["capture_resolution"], [1280, 720])

    def test_official_evaluation_rejects_legacy_resolution_even_when_all_lectures_match(self):
        settings = {**run_settings(), "capture_resolution": [1280, 720]}
        lectures = {key: Lecture({"run": {"settings": settings}}, key) for key in ("L01", "L02", "L03", "L04")}
        result = audit_execution(lectures)
        self.assertEqual(result.ineligible_lectures, set(lectures))
        self.assertEqual(len(result.issues), 1)
        self.assertTrue(all(f"{key}=[1280,720]" in result.issues[0] for key in lectures))

    def test_official_capture_resolution_uses_recorded_dimensions_and_rejects_unknown_or_conflicting_values(self):
        settings = run_settings()
        settings.pop("capture_resolution")
        correct = {"width": 1120, "height": 630}
        cases = (
            ({**settings, "capture_region": correct}, set()),
            ({**settings, "capture_region": {"width": 1120}}, {"L01"}),
            (settings, {"L01"}),
            ({**settings, "capture_region": {"width": 1280, "height": 720}}, {"L01"}),
            ({**run_settings(), "capture_region": {**correct, "height": 720}}, {"L01"}),
        )
        for values, ineligible in cases:
            with self.subTest(settings=values):
                result = audit_execution({"L01": Lecture({"run": {"settings": values}}, "L01")})
                self.assertEqual(result.ineligible_lectures, ineligible)
                if result.issues and "capture_region" not in values:
                    self.assertIn("캡처 해상도 N/A", result.issues[0])
                    self.assertEqual(next(row for row in result.settings if row["setting"] == "capture_resolution")
                                     ["comparison"], "N/A")

    def test_agreement_expected_confusion_and_degeneracy(self):
        result = agreement([(0, 0), (0, 1), (1, 1), (2, 1), (2, 2)])
        self.assertEqual(result["cross_table"], [[1, 1, 0], [0, 1, 0], [0, 1, 1]])
        self.assertEqual((result["exact_pct"], result["mad"]), (60, .4))
        self.assertAlmostEqual(result["cohen_kappa"], 4 / 9)
        self.assertAlmostEqual(result["quadratic_kappa"], 2 / 3)
        self.assertIsNone(agreement([(2, 2)] * 3)["cohen_kappa"])
        self.assertEqual(agreement([(2, 1)])["kappa_na_reason"], "유효 쌍 2개 미만")
        self.assertIsNone(agreement([(1, 1), (2, 2)], pool=False)["cohen_kappa"])

    def test_distribution_and_stratified_bootstrap(self):
        result = distribution([1, 2, None, 3, 4])
        self.assertEqual((result["count"], result["mean"], result["median"]), (4, 2.5, 2.5))
        self.assertAlmostEqual(result["sd"], (5 / 3)**.5)
        self.assertAlmostEqual(result["p95"], 3.85)
        values = [("A", 100), ("B", -100), ("A", 100), ("B", -100)]
        estimate = bootstrap(values, 200)
        self.assertEqual((estimate["estimate"], estimate["low95"], estimate["high95"]), (0, 0, 0))
        self.assertEqual(estimate, bootstrap(values, 200))
        self.assertIsNone(bootstrap([("A", 10)], 20)["low95"])

    def test_quality_and_paired_keys(self):
        rows = [{"question_type": t, "system_score": value, "generation_failed": failed} for t, value, failed in (
            (TYPES[0], 2, False), (TYPES[0], 1, False), (TYPES[0], 0, True), (TYPES[0], None, None),
            (TYPES[2], 2, False),
        )]
        q = quality(rows)
        self.assertEqual((q["qa_n"], q["exact_n"], q["partial_n"], q["wrong_n"]), (3, 1, 1, 1))
        self.assertAlmostEqual(q["exact_pct"], 100 / 3)
        self.assertEqual((q["qa_mean"], q["generated_quality_pct"], q["normalized_quality_pct"]), (1, 100, 62.5))
        a = {"lecture_id": "L", "run_id": "X", "question_id": "Q01", "condition": "full", "system_score": 2}
        b = {**a, "condition": "a", "system_score": 0}
        self.assertEqual(matched([a, b, {**b, "run_id": "Y"}], ("full", "a")), [(a, b)])

    def test_token_subsets_failed_latency_and_frame_scope(self):
        result = tokens({"usage": {"input_tokens": 90, "output_tokens": 10, "cached_input_tokens": 40,
                                    "reasoning_tokens": 2, "total_tokens": 101}}, [])
        self.assertEqual((result["total_tokens"], result["input_plus_output_tokens"]), (101, 100))
        self.assertIsNone(result["api_cost_usd"])
        self.assertIsNone(latency({}, {"first_response_ms": 850}, True, None, [], True)["first_response_s"])
        payload = {"storage_metrics": {"captured_count": 10, "stored_count": 4, "bytes": 800}}
        frame = frame_record({"condition": "full"}, payload, {}, {"parts": [{"image": "f"}, {"text": "t"}]})
        self.assertEqual((frame["reduction_pct"], frame["ai_input_images"]), (60, 1))
        self.assertIsNone(frame_record({"condition": "recent_window"}, payload, {}, None)["reduction_pct"])


class EndToEnd(unittest.TestCase):
    def resolve(self, store):
        review = store.review(1)
        cases = list(review.blind_cases())
        self.assertEqual(len(cases), 2)
        for case in cases:
            self.assertFalse({"condition", "generation_failed", "claude", "latency"} & case.keys())
            if case["question"]["question_type"] == TYPES[2]:
                self.assertEqual(sum(case["scores"][0].values()), sum(case["scores"][1].values()))
                self.assertEqual(len(case["differences"]), 2)
            with self.assertRaisesRegex(ValueError, "두 최초 평가자"):
                store.decide(1, case["key"], case["scores"][0], "합성 합의", LEADER, case["evaluators"][:1])
            store.decide(1, case["key"], case["scores"][0], "합성 합의", LEADER, case["evaluators"])
        return cases

    def verify_reconsensus(self, root, inputs, store, cases):
        revision = store.correction(1, "채점 파일 정정 검증")
        case = next(r for r in cases if r["question"]["question_id"] == "Q01")
        original_path = inputs / "human0-0.json"
        original = json.loads(original_path.read_text(encoding="utf-8"))
        duplicate = root / "identical.json"
        duplicate.write_text(dumps(original), encoding="utf-8")
        self.assertNotEqual(checksum(original_path), checksum(duplicate))
        self.assertTrue(store.import_files([duplicate])[0]["accepted"])
        store.select(revision, checksum(duplicate), "내용 동일, JSON 서식만 변경")
        self.assertEqual(store.review(revision).progress()["totals"]["pending_consensus"], 0)
        changed = root / "changed.json"
        aid = case["key"].split("/")[1]
        row = next(r for r in original["scores"] if r["answer_id"] == aid)
        row.update(score=case["scores"][1]["score"], total_score=case["scores"][1]["score"])
        atomic_json(changed, original)
        self.assertTrue(store.import_files([changed])[0]["accepted"])
        store.select(revision, checksum(changed), "같은 scoring_id에서 최초 점수 변경")
        review = store.review(revision)
        self.assertEqual(review.progress()["totals"]["stale_consensus"], 2)
        stale = {r["key"]: r for r in review.blind_cases() if r["requires_reconsensus"]}
        both = stale[case["key"]]
        self.assertEqual(both["scores"][0], both["scores"][1])
        self.assertIsNone(both["decision"])
        self.assertIsNone(review.score(case["key"], *both["scores"], both["decision"]))
        with self.assertRaisesRegex(ValueError, "미합의"):
            store.freeze_humans(revision)
        for item in stale.values():
            store.decide(revision, item["key"], item["scores"][0], "새 입력 기준 합의", LEADER, item["evaluators"])
        self.assertEqual(store.review(revision).progress()["totals"]["pending_consensus"], 0)
        history = [r for r in store.decision_history(revision) if r["answer_key"] == case["key"]]
        self.assertEqual([r["revision"] for r in history], [1, revision, revision])
        self.assertIsNotNone(history[1]["superseded_at"])
        self.assertNotEqual(history[0]["scores"], history[-1]["scores"])
        self.assertEqual(history[0]["grading_inputs"][0]["scoring_id"], history[-1]["grading_inputs"][0]["scoring_id"])
        self.assertNotEqual(history[0]["grading_inputs"][0]["content_hash"], history[-1]["grading_inputs"][0]["content_hash"])
        self.assertEqual(history[-1]["grading_inputs"][0]["package_hash"], original["package_hash"])
        self.assertTrue(store.review(1).human_confirmed)

    def verify_chart_samples_and_scope(self, data):
        tables = data["tables"]
        charts = {chart.path: chart for chart in catalogue(data)}
        self.assertEqual({row["n"] for row in charts["claude/exact"].rows}, {50})
        self.assertEqual({row["n"] for row in charts["claude/quality"].rows}, {60})
        self.assertEqual(sample_caption(charts["claude/exact"], False), "n=50")
        self.assertEqual({row["n"] for row in charts["experiment1/generation"].rows}, {10})
        self.assertEqual({row["n"] for row in charts["experiment1/paired"].rows}, {60})
        self.assertEqual({row["n"] for row in charts["realtime/latest-accuracy"].rows}, {10})
        base = charts["efficiency/first-response-median"]
        self.assertEqual({r["n"] for r in base.rows}, {60})
        self.assertTrue(all(r["scope"] == "base" and r["condition"] != "hovie_30s" for r in tables["latency"]))
        self.assertTrue(all("hovie_30s" not in r["series"] for chart in charts.values()
                            if chart.path.startswith(("efficiency/", "experiment1/", "experiment2/")) for r in chart.rows))
        latest = charts["realtime/latest-first-response"]
        self.assertEqual({(r["series"], r["n"]) for r in latest.rows},
                         {("full", 10), ("hovie_5s", 10), ("hovie_30s", 10)})
        self.assertIn("질문 후", latest.basis)
        self.assertEqual({r["series"] for r in charts["realtime/latest-question-wait"].rows}, {"hovie_5s", "hovie_30s"})

    def verify_official_configuration_gate(self, root, inputs):
        store = AnalysisStore(root / "official.db")
        originals = [root / f"real-settings-{i}.zip" for i in range(4)]
        for i, path in enumerate(originals):
            repack_settings(inputs / f"leader{i}.zip", path, run_settings(i))
        self.assertTrue(all(row["accepted"] for row in store.import_files([*originals, *inputs.glob("*.json")])))
        self.resolve(store)
        for change, pattern in (
                ({"llm": {**run_settings()["llm"], "model": "other-model"}}, r"llm\.model"),
                ({"launch_interval_s": 2, "preprocess_s": 4}, r"preprocess_s"),
                ({"capture_resolution": [1280, 720]}, r"캡처 해상도 불일치"),
                ({"capture_resolution": None}, r"캡처 해상도 N/A"),
                ({"mock": True}, "모의 API 사용")):
            with self.subTest(change=change):
                target = root / f"noncomparable-{uuid4().hex}.zip"
                repack_settings(inputs / "leader0.zip", target, {**run_settings(), **change})
                self.assertTrue(store.import_files([target])[0]["accepted"])
                store.select(1, checksum(target), "동일 강의 실행 설정 불일치 검증")
                review = store.review(1)
                self.assertEqual(review.progress()["totals"]["pending_consensus"], 0)
                self.assertTrue(any("SYNTH-01" in issue for issue in review.execution.issues))
                with self.assertRaisesRegex(ValueError, pattern):
                    store.freeze_humans(1)
        store.select(1, checksum(originals[0]), "일관된 평가 설정 적용")
        store.freeze_humans(1)
        store.freeze_final(1)
        self.assertTrue(analyze(store.review(1))["analysis_final"])
        self.assertEqual(store.review(1).progress()["totals"]["official_lectures"], 4)

    def test_note_ready_protocol_has_six_blind_answers_and_common_submission_timing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, _ = supply(root, note_ready=True)
            store = AnalysisStore(root / "analysis.db", synthetic=True)
            self.assertTrue(all(row["accepted"] for row in store.import_files(paths.iterdir())))
            self.resolve(store)
            store.freeze_humans(1)
            store.freeze_final(1)
            review = store.review(1)
            self.assertTrue(all(len(q["answers"]) == 6 for lecture in review.lectures.values() for q in lecture.questions))
            totals = review.progress()["totals"]
            self.assertEqual([totals[key] for key in ("hovie_base", "base_answers", "human_base", "claude_valid")],
                             [60, 360, 720, 360])
            self.assertEqual((totals["hovie_additional"], totals["hovie_missing"]), (0, 0))
            data = analyze(review, repetitions=10)
            self.assertEqual({row["condition"] for row in data["tables"]["experiment2"]},
                             {"recent_window", NOTE_READY, "full"})
            paired_hovie = next(row for row in data["tables"]["paired_comparison"] if row["right"] == NOTE_READY)
            self.assertAlmostEqual(paired_hovie["first_response_s_difference"], 2.5)
            self.assertAlmostEqual(paired_hovie["total_response_s_difference"], 1.0)
            self.assertIn("대리 지표", data["timing_limitation"])
            graphs = {chart.path: chart for chart in catalogue(data)}
            self.assertIn("realtime/hovie-standalone", graphs)
            self.assertNotIn("realtime/hovie-score-change", graphs)

    def test_full_synthetic_run_consensus_export_and_reopen(self):
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, _ = supply(root)
            store = AnalysisStore(root / "analysis.db", synthetic=True)
            sources = store.import_files(paths.iterdir())
            self.assertEqual(len(sources), 16)
            self.assertTrue(all(r["accepted"] for r in sources), sources)
            self.assertEqual(store.import_files([paths / "judge0.json"])[0]["message"], "이미 가져온 파일")
            review = store.review(1)
            self.assertEqual(review.human_issues, [])
            totals = review.progress()["totals"]
            for key, value in {
                "official_lectures": 0, "validated_lectures": 4, "questions": 60, "internal_answers": 300, "hovie_base": 60,
                "human_base": 720, "claude_valid": 360, "hovie_additional": 10, "pending_consensus": 2,
            }.items():
                self.assertEqual(totals[key], value, key)
            pending = analyze(review)
            self.assertNotIn("experiment1", pending["tables"])
            self.assertTrue(all(r["actual"] == 10 for r in pending["tables"]["question_counts"]))
            with self.assertRaisesRegex(ValueError, "미합의"):
                store.freeze_humans(1)
            cases = self.resolve(store)
            self.assertEqual(store.evidence(cases[0]["source"], cases[0]["question"]["evidence"]["images"][0]), PIXEL)
            official = AnalysisStore(root / "analysis.db")
            with self.assertRaisesRegex(ValueError, "모의 API 사용"):
                official.freeze_humans(1)
            reopened = AnalysisStore(root / "analysis.db", synthetic=True)
            self.assertEqual(reopened.review(1).progress()["totals"]["pending_consensus"], 0)
            reopened.freeze_humans(1)
            with self.assertRaisesRegex(ValueError, "인간 평가가 확정"):
                official.freeze_final(1)
            reopened.freeze_final(1)
            self.assertFalse(analyze(official.review(1))["analysis_final"])
            self.assertNotIn("experiment2", analyze(official.review(1))["tables"])
            with self.assertRaisesRegex(ValueError, "정정"):
                reopened.decide(1, cases[0]["key"], cases[0]["scores"][1], "불허", LEADER, cases[0]["evaluators"])
            data = analyze(reopened.review(1), repetitions=80)
            self.assertEqual(len(data["tables"]["hovie_deltas"]), 10)
            self.assertEqual(len(data["tables"]["consensus_log"]), 370)
            self.assertEqual(len(data["tables"]["claude_ranking"]), 12)
            full = next(r for r in data["tables"]["quality"] if r["condition"] == "full")
            self.assertEqual((full["qa_n"], full["exact_pct"]), (50, 100))
            self.assertEqual(len([r for r in data["tables"]["raw_results"] if r["condition"] == "full"]), 60)
            paired = next(r for r in data["tables"]["paired_comparison"] if r["right"] == "recent_window")
            self.assertEqual((paired["qa_n"], paired["accuracy_difference_pp"], paired["wins"]), (50, 100, 60))
            self.assertEqual(next(r for r in data["tables"]["token_savings"] if r["metric"] == "input_tokens")["savings_pct"], 50)
            self.assertEqual(data["tables"]["statistics"], analyze(reopened.review(1), repetitions=80)["tables"]["statistics"])
            self.assertEqual(len(analyze(reopened.review(1), Filters(scope="additional"))["tables"]["raw_results"]), 10)
            self.verify_chart_samples_and_scope(data)
            self.verify_reconsensus(root, paths, reopened, cases)
            out = Path(os.environ["CLUE_ANALYSIS_SAMPLE_DIR"]) if os.environ.get("CLUE_ANALYSIS_SAMPLE_DIR") else root
            bundle = export_bundle(reopened, 1, out)
            results = json.loads((bundle / "analysis_results.json").read_text(encoding="utf-8"))
            manifest = json.loads((bundle / "analysis_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(results["settings"]["bootstrap_repetitions"], 10_000)
            self.assertTrue(results["synthetic"])
            self.assertEqual(len(results["manual_consensus_history"]), 2)
            self.assertGreaterEqual(len(results["charts"]), 25)
            self.assertTrue(all(checksum(bundle / name) == digest for name, digest in manifest["files"].items()))
            self.assertEqual(len(list((bundle / "lectures").glob("*.xlsx"))), 4)
            self.assertIn("합성 테스트 데이터", (bundle / "CLUE_Evaluation_Summary.md").read_text(encoding="utf-8"))
            for chart in results["charts"]:
                target = bundle / "charts" / chart["path"]
                self.assertEqual(target.with_suffix(".png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                svg = ET.parse(target.with_suffix(".svg")).getroot()
                self.assertTrue(svg.tag.endswith("svg"))
                self.assertTrue(any("n" in (node.text or "") for node in svg if node.tag.endswith("desc")))
                with target.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
                    source = list(csv.DictReader(f))
                self.assertEqual([float(r["value"]) if r["value"] else None for r in source],
                                 [r["value"] for r in chart["values"]])
                self.assertEqual([int(r["n"]) for r in source], [r["n"] for r in chart["values"]])
            common = (bundle / "CLUE_Evaluation_Summary.md").read_text(encoding="utf-8")
            self.assertIn("생성 n | 통합 품질 (%) | 전체 n", common)
            self.assertIn("일반 공통 n | 통합 품질 순위 | 전체 공통 n", common)
            self.assertEqual((bundle / "csv" / "raw_results.csv").read_bytes()[:3], b"\xef\xbb\xbf")
            with ZipFile(bundle / "CLUE_Final_Evaluation.xlsx") as book:
                self.assertIsNone(book.testzip())
                tree = ET.fromstring(book.read("xl/workbook.xml"))
                self.assertEqual(len(tree.findall(f".//{{{MAIN}}}sheet")), 20)
                sheet = ET.fromstring(book.read("xl/worksheets/sheet17.xml"))
                self.assertIsNotNone(sheet.find(f".//{{{MAIN}}}autoFilter"))
                self.assertTrue(any("=1+9" in (cell.text or "") for cell in sheet.iter(f"{{{MAIN}}}t")))
                self.assertFalse(list(sheet.iter(f"{{{MAIN}}}f")))
            self.assertEqual(reopened.exports()[0]["manifest_hash"], checksum(bundle / "analysis_manifest.json"))
            self.assertTrue(all("합성" not in c.title for c in catalogue(data, "en")))
            self.verify_official_configuration_gate(root, paths)
        self.assertIsNotNone(app)

    def test_faults_conflicts_incomplete_runs_and_claude_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files, _ = supply(root, gaps=True)
            store = AnalysisStore(root / "analysis.db", synthetic=True)
            self.assertTrue(all(r["accepted"] for r in store.import_files(files.iterdir())))
            review = store.review(1)
            self.assertTrue(any("프롬프트" in issue for issue in review.issues))
            totals = review.progress()["totals"]
            self.assertEqual((totals["claude_valid"], totals["claude_unscorable"], totals["claude_error"],
                              totals["hovie_missing"]), (357, 1, 1, 1))
            path = files / "human0-0.json"
            original = json.loads(path.read_text(encoding="utf-8"))
            variant = root / "valid-name.json"
            atomic_json(variant, {**original, "package_hash": "a" * 64})
            bad_owner = root / "owner.json"
            atomic_json(bad_owner, {**original, "evaluator_id": original["owner_id"]})
            self.assertFalse(store.import_files([bad_owner])[0]["accepted"])
            self.assertTrue(store.import_files([variant])[0]["accepted"])
            self.assertTrue(any("상충하는 입력" in issue for issue in store.review(1).issues))
            store.select(1, checksum(variant), "검증 실패 확인")
            self.assertTrue(any("ID 또는 해시 불일치" in issue for issue in store.review(1).issues))
            store.select(1, checksum(path), "합성 충돌에서 검증된 원본 선택")
            self.resolve(store)
            store.freeze_humans(1)
            data = analyze(store.review(1))
            t = data["tables"]
            self.assertEqual(len(t["hovie_deltas"]), 9)
            self.assertTrue(any(r["reason"] == "missing_answer" for r in t["hovie_missing"]))
            failed = [r for r in t["raw_results"] if r["generation_failed"]]
            self.assertEqual(len(failed), 2)
            self.assertTrue(all(r["system_score"] == 0 and r["claude_vote"] and r["consensus"] for r in failed))
            self.assertTrue(all(value == 0 for r in failed for value in r["system_vector"].values()))
            self.assertEqual({r["claude_status"] for r in t["raw_results"] if r["claude_vote"] is None},
                             {"not_received", "unscorable", "technical_error", "answer_missing"})
            self.assertTrue(any(r["category"] == "rate_limit" for r in t["error_events"]))
            retry = next(r for r in t["stability_rows"] if r["retried_answers"] == 1)
            self.assertEqual((retry["recovered_after_retry"], retry["terminal_failure"]), (1, 0))
            self.assertTrue(any(r["condition"] == "recent_window" and r["first_response_s"] is None for r in t["latency_rows"]))
            charts = {chart.path: chart for chart in catalogue(data)}
            self.assertEqual({r["n"] for r in charts["claude/exact"].rows}, {49})
            self.assertEqual({r["n"] for r in charts["claude/quality"].rows}, {59})
            self.assertEqual(next(r["n"] for r in charts["efficiency/first-response-median"].rows
                                  if r["series"] == "recent_window"), 56)
            self.assertEqual(next(r["n"] for r in charts["realtime/latest-first-response"].rows
                                  if r["series"] == "hovie_30s"), 9)
            store.freeze_final(1)
            self.assertFalse(store.review(1).progress()["claude_complete"])
            bad_json, bad_zip = root / "bad.json", root / "bad.zip"
            bad_json.write_text('{"kind":1,"kind":2}', encoding="utf-8")
            with ZipFile(bad_zip, "w") as archive:
                archive.writestr("../escape", "prohibited")
            self.assertTrue(all(not r["accepted"] for r in store.import_files([bad_json, bad_zip])))
            backup, _ = fixture(root, incomplete=True)
            partial = root / "incomplete.zip"
            write_original(partial, backup, AUTHOR)
            self.assertTrue(store.import_files([partial])[0]["accepted"])
            self.assertEqual(len(analyze(store.review(1))["tables"]["incomplete_runs"]), 1)
            self.assertEqual(store.review(1).progress()["totals"]["human_base"], 720)

    def test_original_legacy_map_and_duplicate_answer_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            backup, _ = fixture(root)
            original = root / "original.zip"
            write_original(original, backup, AUTHOR)
            with ZipFile(original) as archive:
                files = {name: archive.read(name) for name in archive.namelist()}
            manifest = json.loads(files["package.json"])
            run = json.loads(files["evaluation.json"])
            for item in manifest["answer_map"]:
                item.pop("generation_failed")
            legacy_contents = (f"{ORIGINAL}/{AUTHOR}/{digest(run)}/{digest(None)}/"
                               f"{digest(manifest['scoring_package'])}")
            manifest["package_id"] = uuid5(NAMESPACE_URL, legacy_contents).hex
            legacy = root / "legacy.zip"
            with ZipFile(legacy, "w") as archive:
                for name, data in {**files, "package.json": dumps(manifest)}.items():
                    archive.writestr(name, data)
            store = AnalysisStore(root / "a.db")
            self.assertTrue(store.import_files([legacy])[0]["accepted"])
            self.assertTrue(any(r["generation_failed"] for r in store.review(1).lectures["L1"].original["answer_map"]))
            run["conditions"][1]["answer_id"] = run["conditions"][0]["answer_id"]
            manifest["evaluation_hash"] = digest(run)
            duplicate = root / "duplicate.zip"
            with ZipFile(duplicate, "w") as archive:
                for name, data in {**files, "package.json": dumps(manifest), "evaluation.json": dumps(run)}.items():
                    archive.writestr(name, data)
            result = store.import_files([duplicate])[0]
            self.assertFalse(result["accepted"])
            self.assertIn("중복 답변", result["message"])

    def test_xlsx_string_cell_limits_and_numeric_cells(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.xlsx"
            write_xlsx(path, {"Demo": [{"answer": "=2+2" + "🙂" * 33_000, "score": 2, "missing": None}]}, "synthetic")
            with ZipFile(path) as workbook:
                sheet = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
                answer = sheet.find(f".//{{{MAIN}}}c[@r='B6']/{{{MAIN}}}is/{{{MAIN}}}t").text
                self.assertTrue(answer.startswith("=2+2"))
                self.assertTrue(answer.endswith(TRUNCATED))
                self.assertLessEqual(len(answer.encode("utf-16-le")) // 2, 32_767)
                self.assertEqual(sheet.find(f".//{{{MAIN}}}c[@r='C6']/{{{MAIN}}}v").text, "2")
                self.assertFalse(list(sheet.iter(f"{{{MAIN}}}f")))

    def test_analysis_entry_point_stays_offline(self):
        script = """
import importlib.abc
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
class BlockRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'openai', 'desktop_app',
                                      'audio_processing', 'frame_processing', 'context_qa', 'rag'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockRuntime())
from final_evaluation.__main__ import main
execute = QApplication.exec
def run(app):
    assert any(w.isVisible() and w.windowTitle().startswith('CLUE') for w in app.topLevelWidgets())
    QTimer.singleShot(0, app.quit)
    return execute()
with TemporaryDirectory() as root, patch.object(QApplication, 'exec', run):
    assert main(['--analysis', '--data-dir', root]) == 0
"""
        result = subprocess.run([sys.executable, "-c", script], text=True, capture_output=True, timeout=30,
                                env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
