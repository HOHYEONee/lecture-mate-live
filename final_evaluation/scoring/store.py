"""Transactional local grading, with durable layouts and immutable final scores."""

from base64 import b64decode, b64encode
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from random import SystemRandom
from uuid import uuid4

from ..dataset import RUBRICS, TYPES, dumps
from ..storage import connection, utc_now
from .packages import BlindPackage, Evidence, SCHEMA, TEAM, evidence_png, validate_blind

SUBSCORES = ("relevance", "validity", "answer_correctness")


def components(question: dict) -> tuple[str, ...]:
    return SUBSCORES if question["question_type"] == TYPES[2] else ("score",)


def scoring_rubric(question: dict) -> dict[str, dict[str, str]]:
    indices = range(1, len(RUBRICS)) if components(question) == SUBSCORES else (0,)
    return {
        RUBRICS[index]: {str(level): text for level, text in enumerate(question["scoring_criteria"][index])}
        for index in indices
    }


def valid_score(value) -> bool:
    return type(value) is int and 0 <= value <= 2


class ScoringStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with connection(path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS run_owners (
                    run_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evidence (
                    run_id TEXT NOT NULL, question_id TEXT NOT NULL, data TEXT NOT NULL,
                    PRIMARY KEY (run_id, question_id)
                );
                CREATE TABLE IF NOT EXISTS packages (
                    package_id TEXT PRIMARY KEY, package_hash TEXT NOT NULL UNIQUE, manifest TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assets (
                    package_id TEXT NOT NULL REFERENCES packages, name TEXT NOT NULL, payload BLOB NOT NULL,
                    PRIMARY KEY (package_id, name)
                );
                CREATE TABLE IF NOT EXISTS scores (
                    scoring_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, package_id TEXT NOT NULL REFERENCES packages,
                    evaluator_type TEXT NOT NULL, evaluator_id TEXT NOT NULL, state TEXT NOT NULL,
                    UNIQUE (run_id, evaluator_type, evaluator_id)
                );
                CREATE TABLE IF NOT EXISTS human_profile (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), evaluator_id TEXT NOT NULL
                );
            """)

    def owner(self, run_id: str) -> str | None:
        with connection(self.path, read_only=True) as db:
            row = db.execute("SELECT owner_id FROM run_owners WHERE run_id=?", (run_id,)).fetchone()
        return row[0] if row else None

    def save_owner(self, run_id: str, owner_id: str) -> None:
        if owner_id not in TEAM:
            raise ValueError("강의 담당자를 팀원 목록에서 선택하세요.")
        with connection(self.path) as db:
            db.execute("""
                INSERT INTO run_owners VALUES (?, ?)
                ON CONFLICT(run_id) DO UPDATE SET owner_id=excluded.owner_id
            """, (run_id, owner_id))

    def evidence(self, run_id: str) -> dict[str, Evidence]:
        with connection(self.path, read_only=True) as db:
            records = db.execute("SELECT question_id, data FROM evidence WHERE run_id=?", (run_id,)).fetchall()
        result = {}
        for qid, data in records:
            content = json.loads(data)
            result[qid] = Evidence(content["text"], tuple(b64decode(image, validate=True) for image in content["images"]))
        return result

    def save_evidence(self, run_id: str, question_id: str, item: Evidence) -> None:
        with connection(self.path) as db:
            db.execute("""
                INSERT INTO evidence VALUES (?, ?, ?)
                ON CONFLICT(run_id, question_id) DO UPDATE SET data=excluded.data
            """, (run_id, question_id, dumps({
                "text": item.text,
                "images": [b64encode(evidence_png(image)).decode("ascii") for image in item.images],
            })))

    @contextmanager
    def edit(self):
        with connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def remember_package(db, package: BlindPackage) -> None:
        identity = package.identity
        current = db.execute("SELECT package_hash FROM packages WHERE package_id=?",
                             (identity["package_id"],)).fetchone()
        if current:
            if current[0] != identity["package_hash"]:
                raise ValueError("같은 패키지 ID의 해시가 다릅니다.")
            return
        db.execute("INSERT INTO packages VALUES (?, ?, ?)",
                   (identity["package_id"], identity["package_hash"], dumps(package.manifest)))
        db.executemany("INSERT INTO assets VALUES (?, ?, ?)", (
            (identity["package_id"], name, data) for name, data in package.assets.items()
        ))

    def load_package(self, package_id: str) -> BlindPackage:
        with connection(self.path, read_only=True) as db:
            row = db.execute("SELECT manifest FROM packages WHERE package_id=?", (package_id,)).fetchone()
            assets = dict(db.execute("SELECT name, payload FROM assets WHERE package_id=?", (package_id,)).fetchall())
        if row is None:
            raise ValueError("저장된 채점 패키지를 찾을 수 없습니다.")
        return validate_blind(json.loads(row[0]), assets)

    def human_profile(self) -> str | None:
        with connection(self.path, read_only=True) as db:
            row = db.execute("SELECT evaluator_id FROM human_profile WHERE singleton=1").fetchone()
        return row[0] if row else None

    def open_scoring(self, package: BlindPackage, evaluator_type: str, evaluator_id: str, initial: dict,
                     *, bind_profile: bool = False) -> dict:
        identity = package.identity
        with self.edit() as db:
            if bind_profile:
                db.execute("INSERT OR IGNORE INTO human_profile VALUES (1, ?)", (evaluator_id,))
                profile = db.execute("SELECT evaluator_id FROM human_profile WHERE singleton=1").fetchone()[0]
                if profile != evaluator_id:
                    raise ValueError("이 로컬 데이터 폴더는 다른 평가자에게 배정되었습니다.")
            row = db.execute("""
                SELECT state FROM scores WHERE run_id=? AND evaluator_type=? AND evaluator_id=?
            """, (identity["run_id"], evaluator_type, evaluator_id)).fetchone()
            if row:
                state = json.loads(row[0])
                if any(state[k] != v for k, v in identity.items()):
                    raise ValueError("이미 시작한 평가 실행입니다. 최초에 사용한 패키지와 해시를 확인하세요.")
                return state
            self.remember_package(db, package)
            now = utc_now()
            state = {"schema_version": SCHEMA, "scoring_id": uuid4().hex, **identity,
                     "owner_id": package.manifest["owner_id"], "evaluator_type": evaluator_type,
                     "evaluator_id": evaluator_id, "started_at": now, "updated_at": now,
                     "finalized_at": None, **initial}
            db.execute("INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?)",
                       (state["scoring_id"], state["run_id"], state["package_id"],
                        evaluator_type, evaluator_id, dumps(state)))
            return state

    def list_scoring(self, evaluator_type: str, evaluator_id: str) -> list[dict]:
        with connection(self.path, read_only=True) as db:
            rows = db.execute("SELECT state FROM scores WHERE evaluator_type=? AND evaluator_id=? ORDER BY rowid DESC",
                              (evaluator_type, evaluator_id)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def state(self, scoring_id: str, evaluator_type: str, evaluator_id: str) -> dict:
        with connection(self.path, read_only=True) as db:
            return self._load_state(db, scoring_id, evaluator_type, evaluator_id)

    @staticmethod
    def _load_state(db, scoring_id, evaluator_type, evaluator_id):
        row = db.execute("SELECT state FROM scores WHERE scoring_id=? AND evaluator_type=? AND evaluator_id=?",
                         (scoring_id, evaluator_type, evaluator_id)).fetchone()
        if not row:
            raise ValueError("해당 평가자의 로컬 채점을 찾을 수 없습니다.")
        return json.loads(row[0])

    @contextmanager
    def update(self, scoring_id: str, evaluator_type: str, evaluator_id: str):
        with self.edit() as db:
            state = self._load_state(db, scoring_id, evaluator_type, evaluator_id)
            if state["finalized_at"] is not None:
                raise ValueError("확정한 채점 결과는 읽기 전용입니다.")
            yield state
            state["updated_at"] = utc_now()
            db.execute("UPDATE scores SET state=? WHERE scoring_id=?", (dumps(state), scoring_id))


class HumanScoring:
    def __init__(self, store: ScoringStore, package: BlindPackage, evaluator_id: str, *, bind_profile=False) -> None:
        if evaluator_id not in TEAM:
            raise ValueError("팀원 평가자를 선택하세요.")
        if evaluator_id == package.manifest["owner_id"]:
            raise ValueError("강의 담당자는 자신의 평가 실행을 채점할 수 없습니다.")
        self.store, self.package, self.evaluator_id = store, package, evaluator_id
        random = SystemRandom()
        orders = {
            q["question_id"]: random.sample(ids, len(ids)) for q in package.questions
            for ids in [[a["answer_id"] for a in q["answers"]]]
        }
        self.scoring_id = store.open_scoring(package, "human", evaluator_id, {
            "evaluator_name": TEAM[evaluator_id], "lecture_title": package.manifest["lecture_title"],
            "orders": orders, "current": 0, "ratings": {},
        }, bind_profile=bind_profile)["scoring_id"]
        self.questions = {q["question_id"]: q for q in package.questions}

    def state(self):
        return self.store.state(self.scoring_id, "human", self.evaluator_id)

    def _update(self):
        return self.store.update(self.scoring_id, "human", self.evaluator_id)

    def rate(self, qid: str, answer_id: str, *, score_key: str | None = None,
             score: int | None = None, note: str | None = None) -> None:
        with self._update() as state:
            if qid not in self.questions or answer_id not in state["orders"][qid]:
                raise ValueError("문항과 답변 ID가 일치하지 않습니다.")
            if qid != self.package.questions[state["current"]]["question_id"]:
                raise ValueError("현재 표시된 문항에서 채점하세요.")
            needed = components(self.questions[qid])
            if score_key is not None and (score_key not in needed or not valid_score(score)):
                raise ValueError("점수는 채점 항목별 0~2점이어야 합니다.")
            if note is not None and not isinstance(note, str):
                raise ValueError("메모는 텍스트로 입력하세요.")
            rating = state["ratings"].setdefault(answer_id, {"scores": {}, "note": "", "total_score": None})
            if score_key is not None:
                rating["scores"][score_key] = score
                if rating["scores"].keys() == set(needed):
                    rating["total_score"] = sum(rating["scores"].values())
            if note is not None:
                rating["note"] = note

    def progress(self, state: dict) -> dict:
        q_counts = Counter()
        missing = 0
        for qid, order in state["orders"].items():
            needed = components(self.questions[qid])
            for aid in order:
                scores = state["ratings"].get(aid, {}).get("scores", {})
                q_counts[qid] += scores.keys() == set(needed)
                missing += len(set(needed).difference(scores))
        return {"questions": sum(q_counts[qid] == len(order) for qid, order in state["orders"].items()),
                "answers": sum(q_counts.values()), "by_question": q_counts, "missing": missing,
                "total": sum(map(len, state["orders"].values()))}

    def move(self, direction: int) -> None:
        with self._update() as state:
            index = state["current"]
            next_index = index + direction
            if direction not in (-1, 1) or not 0 <= next_index < len(self.questions):
                raise ValueError("이동할 문항이 없습니다.")
            qid = self.package.questions[index]["question_id"]
            if direction == 1 and self.progress(state)["by_question"][qid] != len(state["orders"][qid]):
                raise ValueError("현재 문항의 모든 답변을 채점하세요.")
            state["current"] = next_index

    def finalize(self) -> None:
        with self._update() as state:
            if self.progress(state)["missing"]:
                raise ValueError("모든 채점 항목을 입력한 후 확정하세요.")
            state["finalized_at"] = utc_now()

    def export(self) -> dict:
        state = self.state()
        if state["finalized_at"] is None:
            raise ValueError("채점을 최종 확정한 후 내보내세요.")
        output = {k: v for k, v in state.items() if k not in {"orders", "current", "ratings"}}
        scores = []
        for question in self.package.questions:
            qid = question["question_id"]
            for aid in sorted(state["orders"][qid]):
                rating = state["ratings"][aid]
                detail = {"score": rating["scores"]["score"]} if components(question) == ("score",) else (
                    {"subscores": rating["scores"]}
                )
                scores.append({"question_id": qid, "answer_id": aid, **detail,
                               "total_score": rating["total_score"], "note": rating["note"]})
        return {**output, "kind": "clue-human-scores", "status": "finalized", "scores": scores}
