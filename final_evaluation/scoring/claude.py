"""Manual Claude batch exchange. No model or network client is used here."""

from collections import defaultdict, deque
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from random import SystemRandom
from uuid import uuid4

from ..dataset import TYPES, dumps
from ..storage import utc_now
from .packages import SCHEMA, BlindPackage, atomic_zip, check_secret_text, digest, exact, parse_json, write_json
from .store import SUBSCORES, ScoringStore, scoring_rubric, valid_score

PROMPT_VERSION = "2"
PROMPT = Path(__file__).with_name("claude_prompt.txt").read_text(encoding="utf-8")
PROMPT_HASH = sha256(PROMPT.encode("utf-8")).hexdigest()
RESULT_KIND = "clue-claude-batch-result"
MAX_BATCH_SIZE = 15


def split_batches(records: dict, answer_ids: list[str], size: int) -> list[list[str]]:
    if type(size) is not int or not 1 <= size <= MAX_BATCH_SIZE:
        raise ValueError(f"묶음 크기는 1~{MAX_BATCH_SIZE}개로 지정하세요.")
    random = SystemRandom()
    buckets = defaultdict(deque)
    shuffled = list(answer_ids)
    random.shuffle(shuffled)
    for aid in shuffled:
        buckets[records[aid]["question_id"]].append(aid)
    groups = []
    while buckets:
        qids = list(buckets)
        random.shuffle(qids)
        # Service the longest queues first, so residual repeats need fewer batches.
        qids.sort(key=lambda qid: -len(buckets[qid]))
        group = []
        for qid in qids[:size]:
            group.append(buckets[qid].popleft())
            if not buckets[qid]:
                del buckets[qid]
        random.shuffle(group)
        groups.append(group)
    return groups


def batch_upper_bounds(records, size: int) -> tuple[int, int]:
    """The worst case over distinct questions, including the complete rubric and evidence."""
    lengths, images = {}, {}
    for row in records:
        qid = row["question_id"]
        lengths[qid] = max(lengths.get(qid, 0), len(dumps(row)))
        images[qid] = len(row["common_evidence"]["images"])
    return sum(sorted(lengths.values(), reverse=True)[:size]), sum(sorted(images.values(), reverse=True)[:size])


def _date(value):
    if value is None:
        return
    if not isinstance(value, str) or datetime.fromisoformat(value).utcoffset() is None:
        raise ValueError("평가 시각은 시간대를 포함한 ISO 8601 형식이어야 합니다.")


class ClaudeScoring:
    def __init__(self, store: ScoringStore, package: BlindPackage, *, model_name: str = "",
                 model_version: str | None = None, settings: str = "", notes: str = ""):
        self.store, self.package = store, package
        prior = next((s for s in store.list_scoring("llm", "claude") if s["run_id"] == package.identity["run_id"]), None)
        if prior:
            if model_name.strip() and (model_name.strip(), model_version, settings, notes) != (
                prior["model_name"], prior["model_version"], prior["settings"], prior["notes"]
            ):
                raise ValueError("채점을 시작한 Claude 모델과 설정은 변경할 수 없습니다.")
        elif not model_name.strip():
            raise ValueError("공식 평가에 사용할 Claude 모델명을 입력하세요.")
        state = store.open_scoring(package, "llm", "claude", {
            "provider": "Anthropic", "model_name": model_name.strip(), "model_version": model_version,
            "settings": settings, "notes": notes, "lecture_title": package.manifest["lecture_title"],
            "prompt_version": PROMPT_VERSION, "prompt_hash": PROMPT_HASH,
            "batches": {}, "results": {}, "history": [], "imports": [],
        })
        self.scoring_id = state["scoring_id"]
        version = state["prompt_version"]
        if version == "1":
            self.prompt = Path(__file__).with_name("claude_prompt_v1.txt").read_text(encoding="utf-8")
        elif version == PROMPT_VERSION:
            self.prompt = PROMPT
        else:
            raise ValueError("이 실행에서 사용한 표준 프롬프트 버전을 지원하지 않습니다.")
        if sha256(self.prompt.encode("utf-8")).hexdigest() != state["prompt_hash"]:
            raise ValueError("이 실행에서 사용한 표준 프롬프트의 해시가 일치하지 않습니다.")
        self.records = {}
        for question in package.questions:
            rubric = scoring_rubric(question)
            if version == "1":
                # Re-export issued v1 requests with their original fields and rubric ordering.
                context = {"scoring_criteria": {title: list(levels.values()) for title, levels in rubric.items()}}
            else:
                context = {key: question[key] for key in ("reference_time", "trigger_condition", "follow_up")}
                context["scoring_criteria"] = rubric
            for answer in question["answers"]:
                self.records[answer["answer_id"]] = {
                    **answer, "question_id": question["question_id"], "question_type": question["question_type"],
                    "question": question["question"], "expected_answer": question["expected_answer"],
                    "common_evidence": question["evidence"], **context,
                }

    def state(self):
        return self.store.state(self.scoring_id, "llm", "claude")

    def _update(self):
        return self.store.update(self.scoring_id, "llm", "claude")

    def progress(self, state):
        allocated = {aid for batch in state["batches"].values() for aid in batch["answer_ids"]}
        results = state["results"]
        return {
            "total": len(self.records), "allocated": len(allocated), "received": len(results),
            "scored": sum(row["status"] == "scored" for row in results.values()),
            "unscorable": sum(row["status"] == "unscorable" for row in results.values()),
            "technical_errors": sum(row["status"] == "technical_error" for row in results.values()),
            "missing": sorted(self.records.keys() - results.keys()),
        }

    def allocate(self, size: int = MAX_BATCH_SIZE, *, retry: bool = False, reason: str = "") -> tuple[str, ...]:
        with self._update() as state:
            allocated = {aid for batch in state["batches"].values() for aid in batch["answer_ids"]}
            if retry:
                if not reason.strip():
                    raise ValueError("누락 또는 기술 실패 사유를 기록하세요.")
                answers = [aid for aid in self.records if aid in allocated and (
                    aid not in state["results"] or state["results"][aid]["status"] == "technical_error"
                    or bool(state["results"][aid]["missing_evidence"])
                )]
            else:
                answers = [aid for aid in self.records if aid not in allocated]
            if not answers:
                raise ValueError("내보낼 신규 답변 또는 재처리 대상이 없습니다.")
            groups = split_batches(self.records, answers, size)
            ids = tuple(uuid4().hex for _ in groups)
            for batch_id, group in zip(ids, groups):
                state["batches"][batch_id] = {
                    "answer_ids": group, "created_at": utc_now(), "retry": retry, "reason": reason,
                    "method": "individual" if len(group) == 1 else "batch",
                }
            return ids

    @staticmethod
    def _header(state, batch_id, batch):
        return {k: state[k] for k in ("run_id", "dataset_version", "package_id", "package_hash",
                                     "prompt_version", "prompt_hash", "model_name", "model_version")} | {
            "kind": RESULT_KIND, "schema_version": SCHEMA, "batch_id": batch_id, "method": batch["method"],
        }

    def write_batches(self, target: Path, batch_ids: tuple[str, ...]) -> None:
        state = self.state()
        if not batch_ids or len(set(batch_ids)) != len(batch_ids) or any(b not in state["batches"] for b in batch_ids):
            raise ValueError("저장할 Claude 묶음을 확인하세요.")
        with atomic_zip(target) as archive:
            archive.writestr("prompt.txt", self.prompt.encode("utf-8"))
            for batch_id in batch_ids:
                batch = state["batches"][batch_id]
                records = [self.records[aid] for aid in batch["answer_ids"]]
                header = self._header(state, batch_id, batch)
                request = {"result_header": header, "records": records}
                check_secret_text(request)
                write_json(archive, f"{batch_id}/request.json", request)
                names = {name for row in records for name in row["common_evidence"]["images"]}
                for name in sorted(names):
                    archive.writestr(f"{batch_id}/{name}", self.package.assets[name])

    def import_response(self, raw, *, evaluated_at=None):
        _date(evaluated_at)
        data = parse_json(raw)
        with self._update() as state:
            if not isinstance(data, dict) or not isinstance(data.get("batch_id"), str):
                raise ValueError("Claude 결과에 묶음 ID가 필요합니다.")
            batch_id = data["batch_id"]
            batch = state["batches"].get(batch_id)
            if batch is None:
                raise ValueError("이 평가에서 발행한 Claude 묶음이 아닙니다.")
            header = self._header(state, batch_id, batch)
            exact(data, " ".join(header) + " results", "Claude 결과")
            if type(data["schema_version"]) is not int or any(data[k] != v for k, v in header.items()):
                raise ValueError("Claude 결과의 실행, 모델, 스키마 또는 프롬프트 버전이 일치하지 않습니다.")
            if not isinstance(data["results"], list) or not 0 < len(data["results"]) <= len(batch["answer_ids"]):
                raise ValueError("묶음의 결과 레코드 수를 확인하세요.")
            check_secret_text(data)
            fingerprint = digest(data)
            if any(entry["sha256"] == fingerprint for entry in state["imports"]):
                return 0
            verified = {}
            for row in data["results"]:
                record = self._validate_row(row, batch["answer_ids"])
                aid = record["answer_id"]
                if aid in verified:
                    raise ValueError("Claude 결과에 동일한 답변 ID가 중복되어 있습니다.")
                current = state["results"].get(aid)
                if current and (not batch["retry"] or current["status"] == "scored"
                                or current["batch_id"] == batch_id):
                    raise ValueError("이미 기록한 답변입니다. 확정 점수는 다시 평가할 수 없습니다.")
                verified[aid] = {**record, "batch_id": batch_id, "evaluated_at": evaluated_at,
                                 "imported_at": utc_now()}
            for aid, result in verified.items():
                state["history"].append(result)
                state["results"][aid] = result
            state["imports"].append({"batch_id": batch_id, "sha256": fingerprint,
                                     "imported_at": utc_now(), "answer_ids": sorted(verified)})
            return len(verified)

    def _validate_row(self, row, allowed):
        if not isinstance(row, dict) or not isinstance(row.get("answer_id"), str) or row["answer_id"] not in allowed:
            raise ValueError("발행한 묶음과 답변 ID가 일치하지 않습니다.")
        record = self.records[row["answer_id"]]
        status = row.get("status")
        generated = record["question_type"] == TYPES[2]
        expected_fields = "subscores total_score" if status == "scored" and generated else "score"
        exact(row, "question_id answer_id status reason review_required images_seen " + expected_fields, "Claude 점수")
        if (row["question_id"] != record["question_id"] or status not in ("scored", "unscorable", "technical_error")
                or not isinstance(row["reason"], str) or not row["reason"].strip()
                or type(row["review_required"]) is not bool or not isinstance(row["images_seen"], list)
                or not all(isinstance(name, str) for name in row["images_seen"])):
            raise ValueError("Claude 점수의 문항, 상태 또는 근거 형식이 올바르지 않습니다.")
        needed = set(record["common_evidence"]["images"])
        received = set(row["images_seen"])
        if received - needed or len(received) != len(row["images_seen"]):
            raise ValueError("Claude가 확인한 근거 이미지가 묶음의 첨부와 일치하지 않습니다.")
        missing = sorted(needed - received)
        total = None
        if status == "scored":
            if missing:
                raise ValueError("근거 이미지가 누락된 답변은 평가 불가로 기록하세요.")
            if generated:
                exact(row["subscores"], " ".join(SUBSCORES), "유사 문제 세부 점수")
                if any(not valid_score(score) for score in row["subscores"].values()):
                    raise ValueError("세부 점수는 각각 0~2점이어야 합니다.")
                total = sum(row["subscores"].values())
                if type(row["total_score"]) is not int or row["total_score"] != total:
                    raise ValueError("세부 점수와 합계가 일치하지 않습니다.")
            elif valid_score(row["score"]):
                total = row["score"]
            else:
                raise ValueError("일반 점수는 0~2점이어야 합니다.")
        elif row["score"] is not None or not row["review_required"]:
            raise ValueError("평가 불가와 기술 오류에는 점수 null과 검토 필요 상태를 입력하세요.")
        return {**row, "total_score": total, "missing_evidence": missing}

    def finalize(self):
        with self._update() as state:
            if not state["results"]:
                raise ValueError("가져온 Claude 결과가 없습니다.")
            state["finalized_at"] = utc_now()

    def export(self):
        state = self.state()
        if state["finalized_at"] is None:
            raise ValueError("Claude 채점을 최종 확정한 후 내보내세요.")
        progress = self.progress(state)
        return {**state, "kind": "clue-claude-scores",
                "status": "complete" if progress["scored"] == progress["total"] else "finalized_with_gaps",
                "progress": progress}
