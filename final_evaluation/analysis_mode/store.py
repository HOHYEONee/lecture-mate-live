"""Local source ledger, blind adjudication, and immutable analysis revisions."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
import json
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

from ..dataset import TYPES, dumps
from ..hovie import LEGACY_VARIANTS, hovie_variants
from ..scoring.packages import ORIGINAL, TEAM, digest
from ..scoring.store import components, scoring_rubric, valid_score
from ..storage import connection, utc_now
from .execution_settings import ExecutionAudit, audit_execution
from .inputs import CLAUDE, HUMAN, link_scores, read_file, require, score_vector

INVALID_INPUT = (OSError, RuntimeError, OverflowError, EOFError, BadZipFile, ValueError, TypeError,
                 KeyError, AttributeError, IndexError, RecursionError, ZlibError)


@dataclass
class Lecture:
    original: dict
    source: str
    humans: dict = field(default_factory=dict)
    claude: dict | None = None
    human_rows: dict = field(default_factory=dict)
    human_hashes: dict = field(default_factory=dict)
    claude_rows: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)

    @property
    def run_id(self):
        return self.original["run_id"]

    @property
    def lecture_id(self):
        return self.original["lecture_id"]

    @property
    def owner(self):
        return self.original["manifest"]["owner_id"]

    @property
    def questions(self):
        blind = self.original["blind"]
        return blind["questions"] if blind else []

    def pairs(self):
        evaluators = sorted(self.humans)
        if len(evaluators) == 2:
            left, right = (self.human_rows[evaluator] for evaluator in evaluators)
            for q in self.questions:
                for answer in q["answers"]:
                    aid = answer["answer_id"]
                    yield q, answer, left[aid], right[aid]

    def grading_inputs(self, *scores):
        return [{"evaluator_id": evaluator, "initial_score": score, "content_hash": self.human_hashes[evaluator],
                 **{key: self.humans[evaluator][key]
                    for key in ("evaluator_type", "scoring_id", "package_id", "package_hash")}}
                for evaluator, score in zip(sorted(self.humans), scores, strict=True)]


@dataclass
class RunReview:
    version: dict
    lectures: dict
    sources: list
    selections: dict
    decisions: dict
    issues: list
    human_issues: list
    claude_configuration_consistent: bool
    execution: ExecutionAudit
    synthetic: bool

    @cached_property
    def _consensus(self):
        records = []
        for lecture in self.lectures.values():
            for q, answer, left, right in lecture.pairs():
                a, b = score_vector(left, q), score_vector(right, q)
                key = lecture.run_id + "/" + answer["answer_id"]
                saved = self.decisions.get(key)
                if saved and saved.get("grading_inputs") != lecture.grading_inputs(a, b):
                    saved = None
                records.append((key, lecture, q, answer, left, right, a, b, saved))
        return records

    def consensus(self):
        return iter(self._consensus)

    @cached_property
    def stale_cases(self):
        return {key for key, _, _, _, _, _, _, _, saved in self._consensus if key in self.decisions and saved is None}

    @property
    def human_confirmed(self):
        return bool(self.version["human_at"] and not self.execution.issues and not self.stale_cases)

    def score(self, key, a, b, saved):
        if saved:
            return saved["scores"]
        return a if a == b and key not in self.stale_cases else None

    def blind_cases(self):
        """Only this allowlist is available to the adjudication screen."""
        for key, lecture, q, answer, left, right, a, b, saved in self.consensus():
            stale = key in self.stale_cases
            if a == b and not saved and not stale and self.version["parent"] is None:
                continue
            yield {
                "key": key, "source": lecture.source, "lecture_id": lecture.lecture_id,
                "question": {k: q[k] for k in ("question_id", "question_type", "question", "reference_time",
                                               "trigger_condition", "follow_up", "expected_answer", "evidence")},
                "rubric": scoring_rubric(q), "answer": answer["answer"],
                "evaluators": sorted(lecture.humans), "scores": (a, b), "notes": (left["note"], right["note"]),
                "differences": {k: (a[k], b[k]) for k in a if a[k] != b[k]}, "decision": saved,
                "requires_reconsensus": stale,
            }

    def progress(self):
        totals = Counter()
        rows = []
        for lecture in self.lectures.values():
            original = lecture.original
            variants = hovie_variants(original["run"])
            base = [r for r in original["answer_map"] if r.get("variant") in (None, variants[0])]
            base_ids = {r["answer_id"] for r in base}
            dataset_qs = original["run"]["dataset"]["questions"]
            registered = {r["question_id"] for r in original["run"]["questions"]}
            legacy = variants == LEGACY_VARIANTS
            extra_qs = {r["question_id"] for r in original["answer_map"] if legacy and r.get("variant") == "additional_30s"}
            missing = sorted(q["question_id"] for q in dataset_qs
                             if legacy and q["question_type"] == TYPES[-1] and q["question_id"] not in extra_qs)
            scored = Counter(r["status"] for aid, r in lecture.claude_rows.items() if aid in base_ids)
            assessed = {aid: r for aid, r in lecture.claude_rows.items() if aid in base_ids}
            eligible = int(bool(original["blind"]) and lecture.lecture_id not in self.execution.ineligible_lectures)
            counts = {
                "lectures": 1, "official_lectures": eligible if not self.synthetic else 0,
                "validated_lectures": eligible,
                "questions": len(registered), "base_answers": sum(r["generation_failed"] is not None for r in base),
                "internal_answers": sum(r["generation_failed"] is False and r["condition_id"] != "hovie" for r in base),
                "hovie_base": sum(r["generation_failed"] is not None and r["condition_id"] == "hovie" for r in base),
                "human_files": len(lecture.humans), "human_base": sum(len(base_ids & ratings.keys())
                                                                     for ratings in lecture.human_rows.values()),
                "claude_files": int(lecture.claude is not None), "claude_base": len(assessed),
                "claude_valid": scored["scored"], "claude_unscorable": scored["unscorable"],
                "claude_error": scored["technical_error"], "claude_not_received": 90 - len(assessed),
                "claude_evidence_missing": sum(bool(r["missing_evidence"]) for r in assessed.values()),
                "hovie_additional": len(extra_qs), "hovie_missing": len(missing),
                "confirmed_generation_failures": sum(r["generation_failed"] is True for r in original["answer_map"]
                                                     if r.get("variant") is None or r["variant"] in variants),
            }
            totals.update(counts)
            rows.append({"lecture_id": lecture.lecture_id, "run_id": lecture.run_id, "owner_id": lecture.owner,
                         **counts, "hovie_missing_questions": missing, "issues": lecture.issues})
        cases = list(self.consensus())
        totals["requires_consensus"] = sum(a != b or key in self.stale_cases for key, _, _, _, _, _, a, b, _ in cases)
        totals["pending_consensus"] = sum((a != b or key in self.stale_cases) and saved is None
                                         for key, _, _, _, _, _, a, b, saved in cases)
        totals["stale_consensus"] = len(self.stale_cases)
        claude_complete = (totals["claude_files"] == 4 and totals["claude_valid"] == 360
                           and self.claude_configuration_consistent
                           and all(r.claude["status"] == "complete" for r in self.lectures.values()))
        if self.version["human_at"] and not self.human_confirmed:
            stage = "잠정 결과 · 기존 확정 재검증 필요"
        elif self.version["final_at"]:
            stage = "최종 분석 확정"
        elif self.version["human_at"]:
            stage = "인간 평가 확정 · " + ("Claude 교차 평가 완료" if claude_complete else "Claude 교차 평가 일부 미완료")
        elif totals["pending_consensus"]:
            stage = "잠정 결과 · 인간 평가 합의 진행 중"
        elif not self.human_issues:
            stage = "잠정 결과 · 데이터 검증 완료"
        else:
            stage = "잠정 결과 · 데이터 수집 중"
        alerts = list(self.issues)
        if self.stale_cases:
            alerts.append(f"최초 채점 출처 재확인이 필요한 합의 {len(self.stale_cases)}건이 있습니다.")
        return {"stage": stage, "totals": dict(totals), "lectures": rows, "issues": alerts,
                "human_issues": self.human_issues, "claude_complete": claude_complete,
                "claude_configuration_consistent": self.claude_configuration_consistent,
                "execution_issues": self.execution.issues}


class AnalysisStore:
    def __init__(self, path: Path, *, synthetic: bool = False):
        self.path = path
        self.synthetic = synthetic
        path.parent.mkdir(parents=True, exist_ok=True)
        with connection(path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS source (
                    sha TEXT PRIMARY KEY, kind TEXT NOT NULL, run_id TEXT NOT NULL,
                    lecture_id TEXT NOT NULL, original_path TEXT NOT NULL, imported_at TEXT NOT NULL,
                    content_hash TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS asset (
                    sha TEXT NOT NULL REFERENCES source, name TEXT NOT NULL, data BLOB NOT NULL,
                    PRIMARY KEY (sha, name)
                );
                CREATE TABLE IF NOT EXISTS revision (
                    id INTEGER PRIMARY KEY, parent INTEGER REFERENCES revision, reason TEXT NOT NULL,
                    created_at TEXT NOT NULL, human_at TEXT, final_at TEXT, human_pin TEXT, final_pin TEXT
                );
                CREATE TABLE IF NOT EXISTS selection (
                    revision INTEGER NOT NULL REFERENCES revision, slot TEXT NOT NULL, sha TEXT NOT NULL REFERENCES source,
                    reason TEXT NOT NULL, selected_at TEXT NOT NULL, PRIMARY KEY (revision, slot)
                );
                CREATE TABLE IF NOT EXISTS decision (
                    revision INTEGER NOT NULL REFERENCES revision, answer_key TEXT NOT NULL, data TEXT NOT NULL,
                    PRIMARY KEY (revision, answer_key)
                );
                CREATE TABLE IF NOT EXISTS superseded_decision (
                    id INTEGER PRIMARY KEY, revision INTEGER NOT NULL REFERENCES revision, answer_key TEXT NOT NULL,
                    data TEXT NOT NULL, superseded_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS export (
                    id INTEGER PRIMARY KEY, revision INTEGER NOT NULL REFERENCES revision, created_at TEXT NOT NULL,
                    path TEXT NOT NULL, manifest_hash TEXT NOT NULL, settings TEXT NOT NULL
                );
            """)
            db.execute("INSERT OR IGNORE INTO revision (id, reason, created_at) VALUES (1, ?, ?)", ("최초 분석", utc_now()))

    def versions(self):
        with connection(self.path, read_only=True) as db:
            return [dict(row) for row in db.execute("SELECT id, parent, reason, created_at, human_at, final_at FROM revision ORDER BY id")]

    def import_files(self, paths):
        result = []
        for path in sorted(set(map(Path, paths))):
            try:
                checksum, payload, images = read_file(path)
                semantic = digest(payload)
                with self._write() as db:
                    existing = db.execute("SELECT 1 FROM source WHERE sha=?", (checksum,)).fetchone()
                    if not existing:
                        db.execute("INSERT INTO source VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                            checksum, payload["kind"], payload["run_id"], payload["lecture_id"],
                            str(path.resolve()), utc_now(), semantic, dumps(payload),
                        ))
                        db.executemany("INSERT INTO asset VALUES (?, ?, ?)", (
                            (checksum, name, data) for name, data in images.items()
                        ))
                result.append({"file": path.name, "sha256": checksum, "accepted": True,
                               "message": "이미 가져온 파일" if existing else "보존됨"})
            except INVALID_INPUT as exc:
                result.append({"file": path.name, "accepted": False, "message": str(exc)})
        return result

    @contextmanager
    def _write(self):
        with connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def evidence(self, sha, name):
        with connection(self.path, read_only=True) as db:
            row = db.execute("SELECT data FROM asset WHERE sha=? AND name=?", (sha, name)).fetchone()
            return row[0] if row else None

    def source_assets(self, sha):
        with connection(self.path, read_only=True) as db:
            return dict(db.execute("SELECT name, data FROM asset WHERE sha=? ORDER BY name", (sha,)).fetchall())

    @staticmethod
    def slot(payload):
        if payload["kind"] == ORIGINAL:
            return "lecture/" + payload["lecture_id"]
        return "/".join((payload["evaluator_type"], payload["run_id"], payload["evaluator_id"]))

    def _source_rows(self, db):
        sources = []
        for item in db.execute("SELECT * FROM source ORDER BY imported_at, sha"):
            row = dict(item)
            payload = json.loads(row.pop("payload"))
            sources.append({**row, "slot": self.slot(payload), "payload": payload})
        return sources

    def _review(self, db, version_id):
        version = dict(db.execute("SELECT * FROM revision WHERE id=?", (version_id,)).fetchone())
        human_pin = json.loads(version["human_pin"]) if version["human_pin"] else None
        final_pin = json.loads(version["final_pin"]) if version["final_pin"] else None
        selected = {row["slot"]: dict(row) for row in db.execute("SELECT * FROM selection WHERE revision=?", (version_id,))}
        decisions = {row["answer_key"]: json.loads(row["data"])
                     for row in db.execute("SELECT * FROM decision WHERE revision=?", (version_id,))}
        sources = self._source_rows(db)
        groups = defaultdict(list)
        for row in sources:
            groups[row["slot"]].append(row)
        issues, human_issues, chosen = [], [], {}

        def pick(slot, candidates):
            pin = final_pin if final_pin is not None else human_pin if not slot.startswith("llm/") else None
            if pin is not None:
                return next((r for r in candidates if r["sha"] == pin.get(slot)), None)
            if slot in selected:
                return next((r for r in candidates if r["sha"] == selected[slot]["sha"]), None)
            if len({r["content_hash"] for r in candidates}) == 1:
                return candidates[0]
            message = f"{slot} · 상충하는 입력 {len(candidates)}개. 사용할 파일과 사유를 등록하세요."
            issues.append(message)
            if not slot.startswith("llm/"):
                human_issues.append(message)
            return None

        def linked(row, lecture):
            try:
                return link_scores(row["payload"], lecture.original)
            except INVALID_INPUT as exc:
                issue = f"{row['slot']} · {exc}"
                lecture.issues.append(issue)
                issues.append(issue)
                if row["kind"] == HUMAN:
                    human_issues.append(issue)
                return None

        lectures, by_run = {}, {}
        run_groups, score_groups, score_slots = defaultdict(set), defaultdict(set), defaultdict(set)
        for row in sources:
            target = run_groups if row["kind"] == ORIGINAL else score_groups
            ident = row["run_id"] if row["kind"] == ORIGINAL else row["payload"]["scoring_id"]
            target[ident].add(row["content_hash"])
            if row["kind"] != ORIGINAL:
                score_slots[ident].add(row["slot"])
        for ident, hashes in (*run_groups.items(), *score_groups.items()):
            if len(hashes) > 1:
                issues.append(f"{ident} · 동일 실행 또는 채점 ID에 서로 다른 내용이 보존되어 있습니다.")
        for slot, candidates in sorted(groups.items()):
            if not slot.startswith("lecture/"):
                continue
            row = pick(slot, candidates)
            if not row:
                continue
            lecture = Lecture(row["payload"], row["sha"])
            if lecture.run_id in by_run:
                human_issues.append(f"{lecture.run_id} · 여러 강의에 같은 실행 ID가 연결되어 있습니다.")
                continue
            chosen[slot] = row["sha"]
            lectures[lecture.lecture_id] = by_run[lecture.run_id] = lecture
            if not lecture.original["blind"]:
                lecture.issues.append(f"{lecture.lecture_id} · 불완전 원본 실행")
                human_issues.extend(lecture.issues)
        for slot, candidates in sorted(groups.items()):
            if slot.startswith("lecture/"):
                continue
            lecture = by_run.get(candidates[0]["run_id"])
            if not lecture:
                issues.append(f"{slot} · 연결할 원본이 선택되지 않았습니다.")
                continue
            row = pick(slot, candidates)
            if not row:
                continue
            payload = row["payload"]
            pinned = final_pin if final_pin is not None else human_pin if payload["kind"] == HUMAN else None
            if pinned is None and len(score_slots[payload["scoring_id"]]) > 1:
                issue = f"{slot} · 같은 채점 ID가 다른 실행 또는 평가자에 중복 등록되었습니다."
                lecture.issues.append(issue)
                issues.append(issue)
                if payload["kind"] == HUMAN:
                    human_issues.append(issue)
                continue
            scores = linked(row, lecture)
            if scores is None:
                continue
            chosen[slot] = row["sha"]
            if payload["kind"] == HUMAN:
                lecture.humans[payload["evaluator_id"]] = payload
                lecture.human_rows[payload["evaluator_id"]] = scores
                lecture.human_hashes[payload["evaluator_id"]] = row["content_hash"]
            else:
                lecture.claude, lecture.claude_rows = payload, scores
        if len(lectures) != 4 or {lec.owner for lec in lectures.values()} != set(TEAM):
            human_issues.append("서로 다른 담당자의 공식 강의 4개가 필요합니다.")
        for lecture in lectures.values():
            if len(lecture.humans) != 2:
                issue = f"{lecture.lecture_id} · 타 강의 인간 평가자 2명 필요 (현재 {len(lecture.humans)}명)"
                lecture.issues.append(issue)
                human_issues.append(issue)
            if not lecture.claude:
                lecture.issues.append(f"{lecture.lecture_id} · Claude 확정 채점 미연결")
        assignments = Counter(evaluator for lec in lectures.values() for evaluator in lec.humans)
        if any(assignments[evaluator] != 2 for evaluator in TEAM):
            human_issues.append("각 팀원은 담당하지 않은 강의 두 개를 평가해야 합니다.")
        configurations = {dumps({key: lec.claude.get(key) for key in ("model_name", "model_version", "settings",
                            "prompt_version", "prompt_hash")}) for lec in lectures.values() if lec.claude}
        if len(configurations) > 1:
            issues.append("Claude 모델·설정 또는 표준 프롬프트가 실행마다 다릅니다. 교차 검증은 탐색적 결과입니다.")
        execution = audit_execution(lectures, synthetic=self.synthetic)
        if len({hovie_variants(lecture.original["run"]) for lecture in lectures.values() if lecture.original["blind"]}) > 1:
            human_issues.append("이전 Hovie 시간 조건과 노트 갱신 조건을 같은 평가 결과로 확정할 수 없습니다.")
        human_issues.extend(execution.issues)
        for row in sources:
            row["active"] = chosen.get(row["slot"]) == row["sha"]
        return RunReview(version, lectures, sources, selected, decisions,
                         list(dict.fromkeys(issues + human_issues)), human_issues, len(configurations) <= 1,
                         execution, self.synthetic), chosen

    def review(self, version_id):
        with connection(self.path, read_only=True) as db:
            db.execute("BEGIN")
            return self._review(db, version_id)[0]

    def select(self, version_id, sha, reason):
        require(reason.strip(), "원본 또는 재평가 파일 선택 사유를 입력하세요.")
        with self._write() as db:
            version = db.execute("SELECT human_at, final_at FROM revision WHERE id=?", (version_id,)).fetchone()
            row = db.execute("SELECT payload FROM source WHERE sha=?", (sha,)).fetchone()
            require(row is not None, "가져온 파일을 선택하세요.")
            slot = self.slot(json.loads(row[0]))
            require(not version["final_at"] and (not version["human_at"] or slot.startswith("llm/")),
                    "확정된 분석 버전을 변경하려면 정정 버전을 만드세요.")
            db.execute("INSERT OR REPLACE INTO selection VALUES (?, ?, ?, ?, ?)",
                       (version_id, slot, sha, reason.strip(), utc_now()))

    def decide(self, version_id, key, values, reason, operator, confirmed):
        require(operator in TEAM and isinstance(reason, str) and reason.strip(), "합의 담당자와 근거를 입력하세요.")
        with self._write() as db:
            review, _ = self._review(db, version_id)
            require(not review.version["human_at"], "확정된 합의는 정정 버전에서만 변경할 수 있습니다.")
            case = next((case for case in review.blind_cases() if case["key"] == key), None)
            require(case is not None and set(confirmed) == set(case["evaluators"]), "두 최초 평가자의 확인이 필요합니다.")
            require(set(values) == set(components(case["question"])) and all(map(valid_score, values.values())),
                    "각 루브릭 항목에 0·1·2점을 입력하세요.")
            lecture = review.lectures[case["lecture_id"]]
            data = {"scores": values, "reason": reason.strip(), "operator": operator,
                    "confirmed": sorted(confirmed), "decided_at": utc_now(),
                    "grading_ids": [lecture.humans[e]["scoring_id"] for e in case["evaluators"]],
                    "grading_inputs": lecture.grading_inputs(*case["scores"])}
            db.execute("""
                INSERT INTO superseded_decision (revision, answer_key, data, superseded_at)
                    SELECT revision, answer_key, data, ? FROM decision WHERE revision=? AND answer_key=?
            """, (utc_now(), version_id, key))
            db.execute("INSERT OR REPLACE INTO decision VALUES (?, ?, ?)", (version_id, key, dumps(data)))

    def freeze_humans(self, version_id):
        with self._write() as db:
            review, chosen = self._review(db, version_id)
            require(not review.version["human_at"], "이미 인간 평가가 확정되었습니다.")
            require(not review.human_issues, "\n".join(review.human_issues))
            require(not review.progress()["totals"]["pending_consensus"], "미합의 답변을 모두 처리하세요.")
            pin = {slot: sha for slot, sha in chosen.items() if not slot.startswith("llm/")}
            db.execute("UPDATE revision SET human_at=?, human_pin=? WHERE id=?", (utc_now(), dumps(pin), version_id))

    def freeze_final(self, version_id):
        with self._write() as db:
            review, chosen = self._review(db, version_id)
            require(review.human_confirmed and not review.version["final_at"],
                    "인간 평가가 확정된 상태에서 최종 분석을 한 번 확정할 수 있습니다.")
            db.execute("UPDATE revision SET final_at=?, final_pin=? WHERE id=?", (utc_now(), dumps(chosen), version_id))

    def correction(self, parent, reason):
        require(reason.strip(), "정정 사유를 입력하세요.")
        with self._write() as db:
            review, chosen = self._review(db, parent)
            require(review.version["human_at"], "인간 평가 확정 후 정정 버전을 만들 수 있습니다.")
            new_id = db.execute("INSERT INTO revision (parent, reason, created_at) VALUES (?, ?, ?)",
                                (parent, reason.strip(), utc_now())).lastrowid
            db.executemany("INSERT INTO selection VALUES (?, ?, ?, ?, ?)", (
                (new_id, slot, sha, reason.strip(), utc_now()) for slot, sha in chosen.items()
            ))
            db.execute("INSERT INTO decision SELECT ?, answer_key, data FROM decision WHERE revision=?", (new_id, parent))
            return new_id

    def exports(self):
        with connection(self.path, read_only=True) as db:
            return [dict(row) for row in db.execute("SELECT * FROM export ORDER BY id")]

    def decision_history(self, revision):
        with connection(self.path, read_only=True) as db:
            rows = db.execute("""
                WITH RECURSIVE lineage(id, parent) AS (
                    SELECT id, parent FROM revision WHERE id=?
                    UNION ALL SELECT revision.id, revision.parent FROM revision JOIN lineage ON revision.id=lineage.parent
                ), history AS (
                    SELECT revision, answer_key, data, superseded_at FROM superseded_decision
                    UNION ALL SELECT revision, answer_key, data, NULL FROM decision
                )
                SELECT history.*, revision.human_at FROM history
                    JOIN lineage ON lineage.id=history.revision
                    JOIN revision ON revision.id=history.revision
                    ORDER BY history.revision, history.answer_key, history.superseded_at IS NULL, history.superseded_at
            """, (revision,))
            return [{"revision": row["revision"], "answer_key": row["answer_key"],
                     "confirmed_at": row["human_at"] if not row["superseded_at"] else None,
                     "superseded_at": row["superseded_at"], **json.loads(row["data"])} for row in rows]

    def log_export(self, version, path, checksum, settings):
        with self._write() as db:
            db.execute("INSERT INTO export (revision, created_at, path, manifest_hash, settings) VALUES (?, ?, ?, ?, ?)",
                       (version, utc_now(), str(path), checksum, dumps(settings)))
