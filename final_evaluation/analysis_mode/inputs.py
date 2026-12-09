"""Validate STEP 1/2 exports without extracting or modifying them."""

from datetime import datetime
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from ..dataset import Dataset, QIDS, TYPES
from ..hovie import NOTE_READY
from ..scoring.claude import ClaudeScoring, PROMPT_HASH, PROMPT_VERSION
from ..scoring.packages import (
    IMAGE_LIMIT, IMAGE_NAME, JSON_LIMIT, MAX_IMAGES, ORIGINAL, SCHEMA, TEAM, Evidence,
    _original_answer_map, build_blind, digest, evidence_png, parse_json, uuid4_hex,
)
from ..scoring.store import components, valid_score
from ..storage import CONDITIONS

HUMAN, CLAUDE = "clue-human-scores", "clue-claude-scores"
IDENTITY = ("run_id", "lecture_id", "dataset_version", "package_id", "package_hash")
PROMPTS = {PROMPT_VERSION: PROMPT_HASH,
           "1": "2c6ee2594d27abbc935daf74e12cc1773b87b5dae2d257619b460247ab3a7dd2"}
SOURCE_LIMIT = 256 * 1024 * 1024
EVIDENCE_LIMIT = 128 * 1024 * 1024
ZIP_LIMIT = 16 * 1024**3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(stream):
    checksum = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def read_file(path: Path):
    with path.open("rb") as stream:
        require(path.stat().st_size <= ZIP_LIMIT, "입력 파일의 크기 제한을 초과했습니다.")
        checksum = file_hash(stream)
        stream.seek(0)
        if path.suffix.lower() == ".zip":
            with ZipFile(stream) as archive:
                payload, assets = read_original(archive)
        else:
            payload = read_scores(parse_json(stream.read(JSON_LIMIT + 1)))
            assets = {}
        stream.seek(0)
        require(file_hash(stream) == checksum, "가져오는 동안 입력 파일이 변경되었습니다.")
    return checksum, payload, assets


def read_original(archive):
    members = {}
    expanded = 0
    for item in archive.infolist():
        name = item.filename
        path = PurePosixPath(name)
        # Original exports contain regular files and use these exact relative paths.
        safe = (name == str(path) and not path.is_absolute() and ".." not in path.parts
                and "\\" not in name and ":" not in name and not item.is_dir()
                and not item.flag_bits & 1 and item.compress_type in (ZIP_DEFLATED, ZIP_STORED)
                and ((item.external_attr >> 16) & 0o170000) in (0, 0o100000)
                and (name in ("package.json", "evaluation.json", "session/collection.json")
                     or name.startswith(("session/frames/", "session/raw_evidence/"))
                     or IMAGE_NAME.fullmatch(name)))
        require(safe and name not in members, "위험하거나 중복된 ZIP 경로가 있습니다.")
        members[name] = item
        expanded += item.file_size
    require(expanded <= ZIP_LIMIT and len(members) <= 100_000, "ZIP 압축 해제 크기 제한을 초과했습니다.")

    def read(name, limit):
        require(name in members and members[name].file_size <= limit, f"{name} 누락 또는 크기 제한 초과")
        with archive.open(members[name]) as stream:
            data = stream.read(limit + 1)
        require(len(data) <= limit, f"{name} 크기 제한 초과")
        return data

    manifest = parse_json(read("package.json", JSON_LIMIT))
    run = parse_json(read("evaluation.json", SOURCE_LIMIT), limit=SOURCE_LIMIT)
    collection = (parse_json(read("session/collection.json", SOURCE_LIMIT), limit=SOURCE_LIMIT)
                  if "session/collection.json" in members else None)
    lecture = Dataset.from_payload(run["dataset"])
    require(manifest["kind"] == ORIGINAL and type(manifest["schema_version"]) is int
            and manifest["schema_version"] == SCHEMA and run["schema_version"] == SCHEMA
            and lecture.version and uuid4_hex(run["run_id"]) and manifest["run_id"] == run["run_id"]
            and manifest["dataset_version"] == lecture.version and manifest["owner_id"] in TEAM
            and manifest["owner_name"] == TEAM[manifest["owner_id"]], "원본 실행 또는 데이터셋 식별자가 일치하지 않습니다.")
    require(manifest["evaluation_hash"] == digest(run), "원본 평가 결과 해시가 일치하지 않습니다.")
    require(manifest["collection_hash"] == (digest(collection) if collection is not None else None),
            "수집 데이터 해시가 일치하지 않습니다.")
    identity = manifest["scoring_package"]
    raw_map = manifest["answer_map"]
    expected = _original_answer_map(run)
    by_id = {}
    slots = set()
    qtypes = {q.question_id: q.question_type for q in lecture.questions}
    for row in expected:
        aid, qid, condition = (row[key] for key in ("answer_id", "question_id", "condition_id"))
        variant = row.get("variant")
        slot = qid, condition, variant
        require(uuid4_hex(aid) and aid not in by_id and qid in QIDS and slot not in slots
                and ((condition in CONDITIONS and variant is None)
                     or (condition == "hovie" and (variant in (NOTE_READY, "base_5s")
                         or variant == "additional_30s" and qtypes[qid] == TYPES[-1]))),
                "원본에 중복 답변 또는 잘못된 문항·실험 조건이 있습니다.")
        by_id[aid] = row
        slots.add(slot)
    require(len(raw_map) == len(expected), "원본 답변 목록의 개수가 일치하지 않습니다.")
    seen = set()
    for row in raw_map:
        aid = row["answer_id"]
        match = by_id.get(aid, {}).copy()
        if "generation_failed" not in row:
            match.pop("generation_failed", None)
        require(aid not in seen and row == match and type(row.get("generation_failed")) in (bool, type(None)),
                "원본 답변 목록과 저장된 답변이 일치하지 않습니다.")
        seen.add(aid)
    attempts = set()
    for attempt in run["attempts"]:
        aid, number = attempt["answer_id"], attempt["attempt_no"]
        require(aid in by_id and by_id[aid]["condition_id"] in CONDITIONS and type(number) is int
                and number >= 1 and (aid, number) not in attempts, "잘못되었거나 중복된 시도 기록입니다.")
        attempts.add((aid, number))
    archive_id = uuid5(NAMESPACE_URL, f"{ORIGINAL}/{manifest['owner_id']}/{digest(run)}/{digest(collection)}"
                       f"/{digest(identity)}")
    current_id = uuid5(NAMESPACE_URL, f"{ORIGINAL}/{manifest['owner_id']}/{digest(run)}/{digest(collection)}"
                       f"/{digest(identity)}/{digest(raw_map)}").hex
    previous_id = archive_id.hex if all("generation_failed" not in row for row in raw_map) else current_id
    require(manifest["package_id"] in (current_id, previous_id), "원본 패키지 ID가 일치하지 않습니다.")
    assets, evidence = {}, {}
    names = {name for name in members if IMAGE_NAME.fullmatch(name)}
    require(sum(members[name].file_size for name in names) <= EVIDENCE_LIMIT, "공통 근거 이미지 크기 제한 초과")
    for name in sorted(names):
        data = evidence_png(read(name, IMAGE_LIMIT))
        require(sha256(data).hexdigest() == IMAGE_NAME.fullmatch(name)[1], "공통 근거 이미지 해시 불일치")
        assets[name] = data
    blind = None
    common = manifest["common_evidence"]
    if identity is not None:
        require(set(common) == set(QIDS), "공통 근거와 문항의 연결이 누락되었습니다.")
        used = set()
        for qid, item in common.items():
            images = item["images"]
            require(isinstance(item["text"], str) and isinstance(images, list) and len(images) <= MAX_IMAGES
                    and len(set(images)) == len(images), "공통 근거 형식 오류")
            evidence[qid] = Evidence(item["text"], tuple(assets[name] for name in images))
            used.update(images)
        require(names == used, "채점에 사용된 근거 목록과 원본 ZIP이 일치하지 않습니다.")
        blind = build_blind(run, manifest["owner_id"], evidence)
        require(blind.identity == identity, "블라인드 패키지 ID 또는 해시가 일치하지 않습니다.")
    else:
        require(common is None and not names, "불완전 실행의 공통 근거 구조가 올바르지 않습니다.")
    # Preserve the manifest as supplied, including old answer-map schemas.
    return {"kind": ORIGINAL, "manifest": manifest, "run": run, "collection": collection,
            "lecture_id": lecture.lecture_id, "run_id": run["run_id"], "answer_map": expected,
            "blind": blind.manifest if blind else None}, assets


def read_scores(payload):
    kind = payload["kind"]
    require(kind in (HUMAN, CLAUDE) and type(payload["schema_version"]) is int
            and payload["schema_version"] == SCHEMA and uuid4_hex(payload["run_id"])
            and uuid4_hex(payload["scoring_id"]) and isinstance(payload["lecture_id"], str)
            and bool(payload["lecture_id"].strip()) and payload["owner_id"] in TEAM
            and bool(re.fullmatch("[a-f0-9]{32}", payload["package_id"]))
            and all(re.fullmatch("[a-f0-9]{64}", payload[key]) for key in ("dataset_version", "package_hash")),
            "채점 파일 식별자 또는 스키마 오류")
    require(isinstance(payload["finalized_at"], str)
            and datetime.fromisoformat(payload["finalized_at"]).utcoffset() is not None, "확정 시각이 필요합니다.")
    if kind == HUMAN:
        require(payload["status"] == "finalized" and payload["evaluator_type"] == "human"
                and payload["evaluator_id"] in TEAM and payload["evaluator_id"] != payload["owner_id"]
                and isinstance(payload["scores"], list), "확정된 타 강의 인간 채점이 필요합니다.")
    else:
        require(payload["status"] in ("complete", "finalized_with_gaps") and payload["evaluator_type"] == "llm"
                and payload["evaluator_id"] == "claude" and payload["provider"] == "Anthropic"
                and isinstance(payload["model_name"], str) and bool(payload["model_name"].strip())
                and payload["prompt_hash"] == PROMPTS.get(payload["prompt_version"])
                and payload["prompt_version"] in PROMPTS and isinstance(payload["results"], dict)
                and bool(payload["results"]), "Claude 채점 확정 상태, 모델 또는 표준 프롬프트가 올바르지 않습니다.")
    return payload


def score_vector(row, question):
    keys = components(question)
    values = {"score": row.get("score")} if keys == ("score",) else row.get("subscores")
    require(isinstance(values, dict) and set(values) == set(keys)
            and all(valid_score(value) for value in values.values())
            and type(row["total_score"]) is int and row["total_score"] == sum(values.values()), "루브릭 점수 또는 합계 오류")
    return values


def link_scores(payload, original):
    blind = original["blind"]
    require(blind is not None and all(payload[key] == blind[key] for key in (*IDENTITY, "owner_id")),
            "채점 파일과 원본의 실행·강의·데이터셋·패키지 ID 또는 해시 불일치")
    questions = {answer["answer_id"]: q for q in blind["questions"] for answer in q["answers"]}
    human = payload["kind"] == HUMAN
    items = ((item["answer_id"], item) for item in payload["scores"]) if human else payload["results"].items()
    # Reuse STEP 2's result schema and evidence checks without creating a grading session.
    validator = object.__new__(ClaudeScoring)
    validator.records = {aid: {**q, "common_evidence": q["evidence"]} for aid, q in questions.items()}
    rows = {}
    for aid, item in items:
        q = questions.get(aid)
        require(q and aid not in rows and item["answer_id"] == aid and item["question_id"] == q["question_id"],
                "원본에 없는 답변, 다른 문항 또는 중복 채점")
        if human:
            require(isinstance(item["note"], str), "인간 평가 메모 형식 오류")
            score_vector(item, q)
        else:
            fields = {"question_id", "answer_id", "status", "reason", "review_required", "images_seen",
                      "score", "subscores", "total_score"}
            raw_row = {key: value for key, value in item.items() if key in fields}
            if "subscores" not in raw_row:
                raw_row.pop("total_score")
            checked = validator._validate_row(raw_row, questions.keys())
            require(checked["total_score"] == item["total_score"]
                    and checked["missing_evidence"] == item["missing_evidence"], "Claude 점수·근거 자료 불일치")
            batch = payload["batches"][item["batch_id"]]
            require(aid in batch["answer_ids"], "Claude 채점 묶음과 답변 ID 불일치")
        rows[aid] = item
    if human:
        require(rows.keys() == questions.keys(), "확정 인간 평가 파일에 채점이 누락되었습니다.")
    else:
        complete = sum(item["status"] == "scored" for item in rows.values()) == len(questions)
        require(complete == (payload["status"] == "complete"), "Claude 진행률 상태가 실제 채점과 다릅니다.")
    return rows
