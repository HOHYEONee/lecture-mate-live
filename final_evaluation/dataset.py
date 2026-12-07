"""Validated authoring drafts and content-addressed dataset versions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import uuid4

TYPES = (
    "예시 등장 이유 설명", "풀이 방법 비교", "유사 문제 생성", "시각 정보 이해",
    "과거 맥락 및 연속 대화", "최신 맥락 및 참조 대상 이해",
)
RUBRICS = ("정확성", "강의 개념과의 관련성", "문제의 논리적·수학적 타당성", "정답 및 풀이의 정확성")
QIDS = tuple(f"Q{n:02}" for n in range(1, 16))
SCHEMA = 1


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            import os

            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_lecture_time(value: str) -> int:
    if re.fullmatch(r"(?:\d+:)?\d+:[0-5]\d(?:\.\d{1,3})?", value.strip()) is None:
        raise ValueError("강의 시각을 MM:SS 또는 HH:MM:SS 형식으로 입력하세요.")
    *leading, last = value.strip().split(":")
    if len(leading) == 2 and int(leading[-1]) >= 60:
        raise ValueError("시간을 포함할 경우 분은 00~59여야 합니다.")
    whole, _, fraction = last.partition(".")
    return (sum(int(field) * 60 ** n for n, field in enumerate(reversed(leading), 1))
            + int(whole)) * 1000 + int(fraction.ljust(3, "0"))


@dataclass(frozen=True)
class Question:
    question_id: str
    question_type: str = ""
    reference_time: str = ""
    trigger_condition: str = ""
    question: str = ""
    follow_up: bool = False
    expected_answer: str = ""
    scoring_criteria: tuple[tuple[str, str, str], ...] = (("", "", ""),) * len(RUBRICS)

    def errors(self) -> tuple[str, ...]:
        errors = []
        for value, label in (
            (self.trigger_condition, "실행 조건"), (self.question, "질문"), (self.expected_answer, "모범답안"),
        ):
            if not value.strip():
                errors.append(label)
        if self.question_type not in TYPES:
            errors.append("질문 유형")
        try:
            parse_lecture_time(self.reference_time)
        except ValueError:
            errors.append("참고 시점")
        if self.question_id == QIDS[0] and self.follow_up:
            errors.append("첫 문항의 연속 질문 지정")
        indices = range(1, 4) if self.question_type == TYPES[2] else (0,)
        for index in indices:
            if any(not entry.strip() for entry in self.scoring_criteria[index]):
                errors.append(f"{RUBRICS[index]} 0~2점 기준")
        return tuple(errors)


@dataclass(frozen=True)
class Dataset:
    draft_id: str
    lecture_id: str = ""
    title: str = ""
    source: str = ""
    questions: tuple[Question, ...] = tuple(Question(qid) for qid in QIDS)
    parent_version: str | None = None
    version: str | None = None

    @classmethod
    def draft(cls) -> Dataset:
        return cls(uuid4().hex)

    def payload(self) -> dict:
        return {"schema_version": SCHEMA, **asdict(self)}

    def errors(self) -> dict[str, tuple[str, ...]]:
        errors = {}
        lecture = tuple(label for value, label in ((self.lecture_id, "강의 ID"), (self.title, "강의 제목"))
                        if not value.strip())
        if lecture:
            errors["강의"] = lecture
        for question in self.questions:
            if missing := question.errors():
                errors[question.question_id] = missing
        return errors

    def digest(self) -> str:
        payload = self.payload()
        del payload["version"]
        del payload["draft_id"]
        return sha256(dumps(payload).encode()).hexdigest()

    def finalize(self) -> Dataset:
        from dataclasses import replace

        if self.errors():
            raise ValueError("강의와 Q01~Q15의 필수 항목을 모두 작성하세요.")
        return replace(self, version=self.digest())

    def clone(self) -> Dataset:
        from dataclasses import replace

        return replace(self, draft_id=uuid4().hex, version=None,
                       parent_version=self.version or self.parent_version)

    @classmethod
    def from_payload(cls, payload: dict) -> Dataset:
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA:
            raise ValueError("지원하지 않는 데이터셋 형식입니다.")
        try:
            fields = {key: payload[key] for key in ("draft_id", "lecture_id", "title", "source")}
            if any(not isinstance(value, str) for value in fields.values()):
                raise ValueError
            if not re.fullmatch(r"[0-9a-f]{32}", fields["draft_id"]):
                raise ValueError
            versions = {key: payload.get(key) for key in ("version", "parent_version")}
            if any(v is not None and (not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v))
                   for v in versions.values()):
                raise ValueError
            questions = []
            for entry in payload["questions"]:
                question = Question(**{**entry, "scoring_criteria": tuple(
                    tuple(items) for items in entry["scoring_criteria"]
                )})
                fields_to_check = (question.question_type, question.reference_time, question.trigger_condition,
                                   question.question, question.expected_answer)
                if (any(not isinstance(v, str) for v in fields_to_check) or type(question.follow_up) is not bool
                        or question.question_type not in ("", *TYPES)
                        or len(question.scoring_criteria) != len(RUBRICS)
                        or any(len(row) != 3 or any(not isinstance(v, str) for v in row)
                               for row in question.scoring_criteria)
                        or question.question_id == QIDS[0] and question.follow_up):
                    raise ValueError
                questions.append(question)
            if tuple(q.question_id for q in questions) != QIDS:
                raise ValueError
            dataset = cls(**fields, **versions, questions=tuple(questions))
            if dataset.version is not None and (dataset.errors() or dataset.digest() != dataset.version):
                raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError("강의 정보, Q01~Q15 형식 또는 확정 버전의 해시를 확인하세요.") from exc
        return dataset
