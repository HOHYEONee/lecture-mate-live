"""Original run export and an allowlisted, content-addressed blind archive."""

from contextlib import contextmanager
from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from random import Random
import re
from struct import unpack
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import MappingProxyType
from uuid import NAMESPACE_URL, UUID, uuid5
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import crc32, error as ZlibError

from ..dataset import Dataset, QIDS, RUBRICS, TYPES, Question, dumps
from ..hovie import HOVIE_CONDITIONS, LEGACY_VARIANTS, NOTE_READY, hovie_variants
from ..storage import CONDITIONS, LABELS, connection, read_run

TEAM = MappingProxyType({
    "kang-hohyeon": "강호현", "kim-hyeyeon": "김혜연",
    "shin-hyeyeon": "신혜연", "shim-yeongjin": "심영진",
})
SCHEMA = 1
BLIND = "clue-blind-scoring"
ORIGINAL = "clue-original-evaluation"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
IMAGE_LIMIT = 8 * 1024 * 1024
JSON_LIMIT = 32 * 1024 * 1024
ARCHIVE_LIMIT = 128 * 1024 * 1024
MAX_IMAGES = 4
IMAGE_NAME = re.compile(r"evidence/([a-f0-9]{64})\.png")
SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{15,}|github_pat_[A-Za-z0-9_]{15,}|"
    r"AKIA[A-Z0-9]{16})\b|(?:api[_ -]?key\s*[:=]\s*|bearer\s+)[\w.\-]{12,}", re.I
)
SECRET_FIELDS = frozenset({
    "api_key", "openai_api_key", "anthropic_api_key", "authorization", "access_token",
    "secret", "password", "credentials", "environment_variables", "env", "private_key",
})


def digest(value) -> str:
    return sha256(dumps(value).encode("utf-8")).hexdigest()


def parse_json(data, *, limit=JSON_LIMIT):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON에 중복 키가 있습니다.")
        return result

    def reject_constant(_):
        raise ValueError("JSON에 유한하지 않은 숫자가 있습니다.")

    if len(data) > limit:
        raise ValueError("JSON 크기 제한을 초과했습니다.")
    return json.loads(data, object_pairs_hook=unique, parse_constant=reject_constant)


def exact(value, keys, label):
    if type(value) is not dict or value.keys() != set(keys.split()):
        raise ValueError(f"{label}의 필드 또는 구조가 올바르지 않습니다.")


def uuid4_hex(value) -> bool:
    return bool(isinstance(value, str) and re.fullmatch("[a-f0-9]{32}", value) and UUID(value).version == 4)


def check_secret_text(value) -> None:
    if SECRET.search(dumps(value)):
        raise ValueError("공유 데이터의 텍스트에서 자격 증명 패턴을 발견했습니다. 원본과 근거를 확인하세요.")


def clean_settings(value):
    if isinstance(value, dict):
        return {key: clean_settings(item) for key, item in value.items() if key.casefold() not in SECRET_FIELDS}
    if isinstance(value, list):
        return [clean_settings(item) for item in value]
    return value


def evidence_png(data: bytes, *, strip_metadata: bool = False) -> bytes:
    """Accept bounded PNGs and remove ancillary metadata when authoring evidence."""
    if not PNG_MAGIC == data[:8] or not 30 <= len(data) <= IMAGE_LIMIT:
        raise ValueError("근거 이미지의 PNG 형식 또는 크기가 올바르지 않습니다.")
    offset, has_data = 8, False
    chunks = []
    while offset + 12 <= len(data):
        size, tag = unpack(">I4s", data[offset:offset + 8])
        end = offset + 12 + size
        if end > len(data) or crc32(data[offset + 4:end - 4]) != int.from_bytes(data[end - 4:end], "big"):
            break
        if offset == 8:
            if tag != b"IHDR" or size != 13:
                break
            width, height = unpack(">II", data[offset + 8:offset + 16])
            if not 0 < width * height <= 12_000_000 or max(width, height) > 8192:
                raise ValueError("근거 이미지의 해상도가 너무 크거나 올바르지 않습니다.")
        elif tag == b"IHDR":
            break
        if tag in (b"IHDR", b"IDAT", b"PLTE", b"tRNS", b"IEND"):
            chunks.append(data[offset:end])
        elif not strip_metadata or not tag[:1].islower():
            raise ValueError("근거 PNG에 허용되지 않은 메타데이터가 있습니다.")
        has_data |= tag == b"IDAT"
        if tag == b"IEND":
            if size == 0 and has_data and end == len(data):
                return PNG_MAGIC + b"".join(chunks)
            break
        offset = end
    raise ValueError("근거 PNG가 손상되었습니다.")


@dataclass(frozen=True)
class Evidence:
    text: str = ""
    images: tuple[bytes, ...] = ()


@dataclass(frozen=True)
class BlindPackage:
    manifest: dict
    assets: MappingProxyType

    @property
    def identity(self):
        keys = ("run_id", "lecture_id", "dataset_version", "package_id", "package_hash")
        return {key: self.manifest[key] for key in keys}

    @property
    def questions(self):
        return self.manifest["questions"]


def missing_hovie_additional(run: dict) -> tuple[str, ...]:
    if hovie_variants(run) != LEGACY_VARIANTS:
        return ()
    recorded = {row["question_id"] for row in run["hovie"] if row["variant"] == "additional_30s"}
    return tuple(q["question_id"] for q in run["dataset"]["questions"]
                 if q["question_type"] == TYPES[-1] and q["question_id"] not in recorded)


def official_answers(run: dict, dataset: Dataset, *, require_note_ready=False):
    by_question = {qid: [] for qid in QIDS}
    issues, seen = [], set()
    saved_questions = {row["question_id"]: row for row in run["questions"]}
    conditions = {(row["question_id"], row["condition_id"]): row for row in run["conditions"]}
    hovie = {(row["question_id"], row["variant"]): row for row in run["hovie"]}
    variants = (NOTE_READY,) if require_note_ready else hovie_variants(run)

    def append(qid, row, answer, label, valid):
        answer_id = row.get("answer_id")
        if not valid or not isinstance(answer, str) or not uuid4_hex(answer_id):
            issues.append(f"{qid} · {label}의 저장 결과 누락 또는 형식 오류")
        elif answer_id in seen:
            issues.append(f"{qid} · {label}의 답변 ID 중복")
        else:
            seen.add(answer_id)
            by_question[qid].append({"answer_id": answer_id, "answer": answer})

    for question in dataset.questions:
        qid = question.question_id
        metadata = saved_questions.get(qid, {}).get("metadata", {})
        if (metadata.get("dataset_version") != dataset.version
                or metadata.get("lecture_id") != dataset.lecture_id
                or metadata.get("run_id") != run["run_id"]
                or metadata.get("question") != question.question):
            issues.append(f"{qid} · 고정된 문항 또는 평가 실행 매핑 불일치")
        for condition in CONDITIONS:
            row = conditions.get((qid, condition), {})
            result = row.get("result") or {}
            answer = result.get("answer")
            append(qid, row, answer, LABELS[condition], row.get("status") == "saved"
                   and result.get("answer_id") == row.get("answer_id")
                   and result.get("condition_id") == condition
                   and isinstance(answer, str) and bool(answer.strip()))
        for variant in variants:
            row = hovie.get((qid, variant))
            if row is None and variant == "additional_30s":
                continue
            row = row or {}
            record = row.get("record") or {}
            answer = record.get("answer")
            valid = (record.get("question") == question.question and record.get("question_type") == question.question_type
                     and type(record.get("failed")) is bool and isinstance(answer, str)
                     and (record["failed"] or bool(answer.strip()))
                     and (variant != "additional_30s" or question.question_type == TYPES[-1]))
            label = {NOTE_READY: "Hovie 노트 갱신", "base_5s": "Hovie 5초", "additional_30s": "Hovie 30초"}[variant]
            append(qid, row, answer, label, valid)
    if set(saved_questions) - set(QIDS) or len(saved_questions) != len(run["questions"]):
        issues.append("등록되지 않은 문항 또는 중복 문항이 있습니다.")
    if any(qid not in by_question or condition not in CONDITIONS for qid, condition in conditions):
        issues.append("등록되지 않은 내부 조건 또는 문항이 있습니다.")
    if any(qid not in by_question or variant not in HOVIE_CONDITIONS for qid, variant in hovie):
        issues.append("등록되지 않은 Hovie 변형 또는 문항이 있습니다.")
    if len(conditions) != len(run["conditions"]) or len(hovie) != len(run["hovie"]):
        issues.append("같은 문항과 조건의 답변이 중복되었습니다.")
    if issues:
        raise ValueError("공식 블라인드 패키지에는 기본 답변 90개가 필요합니다.\n" + "\n".join(issues))
    return by_question


def _question_payload(question: Question) -> dict:
    payload = {field.name: getattr(question, field.name) for field in fields(Question)}
    # Only the active rubric is relevant to the evaluator.
    payload["scoring_criteria"] = [
        list(scores) if (index > 0) == (question.question_type == TYPES[2]) else ["", "", ""]
        for index, scores in enumerate(question.scoring_criteria)
    ]
    return payload


def build_blind(run: dict, owner: str, evidence: dict[str, Evidence] | None = None, *, require_note_ready=False) -> BlindPackage:
    dataset = Dataset.from_payload(run["dataset"])
    if owner not in TEAM or dataset.version is None or not uuid4_hex(run["run_id"]):
        raise ValueError("강의 담당자, 실행 ID와 확정 데이터셋을 확인하세요.")
    answers = official_answers(run, dataset, require_note_ready=require_note_ready)
    questions, assets = [], {}
    for question in dataset.questions:
        qid = question.question_id
        item = (evidence or {}).get(qid, Evidence())
        if len(item.images) > MAX_IMAGES:
            raise ValueError(f"{qid}에는 근거 이미지 {MAX_IMAGES}장까지 첨부할 수 있습니다.")
        names = []
        for image in item.images:
            clean = evidence_png(image)
            name = f"evidence/{sha256(clean).hexdigest()}.png"
            names.append(name)
            assets[name] = clean
        questions.append({
            **_question_payload(question),
            "evidence": {"text": item.text, "images": list(dict.fromkeys(names))},
            "answers": sorted(answers[qid], key=lambda answer: answer["answer_id"]),
        })
    payload = {"kind": BLIND, "schema_version": SCHEMA, "run_id": run["run_id"],
               "lecture_id": dataset.lecture_id, "lecture_title": dataset.title,
               "owner_id": owner, "dataset_version": dataset.version, "questions": questions}
    payload["package_id"] = uuid5(NAMESPACE_URL, f"{BLIND}/{digest(payload)}").hex
    for question in questions:
        random = Random(f"{payload['package_id']}/{question['question_id']}")
        random.shuffle(question["answers"])
        if question["answers"] == answers[question["question_id"]]:
            swap = random.randrange(1, len(question["answers"]))
            question["answers"][0], question["answers"][swap] = question["answers"][swap], question["answers"][0]
    payload["package_hash"] = digest(payload)
    return validate_blind(payload, assets)


def validate_blind(manifest: dict, assets: dict[str, bytes]) -> BlindPackage:
    exact(manifest, "kind schema_version run_id lecture_id lecture_title owner_id dataset_version package_id package_hash questions",
          "채점 패키지")
    if (manifest["kind"] != BLIND or type(manifest["schema_version"]) is not int or manifest["schema_version"] != SCHEMA
            or not uuid4_hex(manifest["run_id"]) or manifest["owner_id"] not in TEAM
            or any(not isinstance(manifest[k], str) or not manifest[k].strip() for k in ("lecture_id", "lecture_title"))
            or not re.fullmatch(r"[a-f0-9]{64}", manifest["dataset_version"] or "")
            or not re.fullmatch(r"[a-f0-9]{32}", manifest["package_id"] or "")
            or digest({k: v for k, v in manifest.items() if k != "package_hash"}) != manifest["package_hash"]):
        raise ValueError("채점 패키지의 식별자, 버전 또는 해시가 올바르지 않습니다.")
    questions = manifest["questions"]
    if not isinstance(questions, list) or len(questions) != len(QIDS):
        raise ValueError("블라인드 패키지에 Q01~Q15가 필요합니다.")
    seen, image_names = set(), set()
    question_fields = " ".join(field.name for field in fields(Question))
    for qid, entry in zip(QIDS, questions):
        exact(entry, f"{question_fields} evidence answers", "채점 문항")
        rubric = entry["scoring_criteria"]
        values = {field.name: entry[field.name] for field in fields(Question) if field.name != "scoring_criteria"}
        if (values["question_id"] != qid or type(values["follow_up"]) is not bool
                or any(not isinstance(v, str) for k, v in values.items() if k != "follow_up")
                or not isinstance(rubric, list) or len(rubric) != len(RUBRICS)
                or any(not isinstance(row, list) or len(row) != 3
                       or not all(isinstance(v, str) for v in row) for row in rubric)
                or Question(**values, scoring_criteria=tuple(map(tuple, rubric))).errors()):
            raise ValueError(f"{qid} 문항 또는 채점 기준이 올바르지 않습니다.")
        count = entry["answers"]
        expected = {6, 7} if entry["question_type"] == TYPES[-1] else {6}
        if not isinstance(count, list) or len(count) not in expected:
            raise ValueError(f"{qid}의 답변 수가 올바르지 않습니다.")
        for answer in count:
            exact(answer, "answer_id answer", "블라인드 답변")
            answer_id = answer["answer_id"]
            if not uuid4_hex(answer_id) or answer_id in seen or not isinstance(answer["answer"], str):
                raise ValueError(f"{qid}의 답변 ID 또는 답변 형식이 올바르지 않습니다.")
            seen.add(answer_id)
        common = entry["evidence"]
        exact(common, "text images", "공통 근거")
        names = common["images"]
        if (not isinstance(common["text"], str) or not isinstance(names, list) or len(names) > MAX_IMAGES
                or any(not isinstance(name, str) or not IMAGE_NAME.fullmatch(name) for name in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"{qid}의 공통 근거 형식이 올바르지 않습니다.")
        image_names.update(names)
    if set(assets) != image_names:
        raise ValueError("근거 이미지가 누락되었거나 참조되지 않은 파일이 있습니다.")
    if sum(map(len, assets.values())) + len(dumps(manifest).encode("utf-8")) > ARCHIVE_LIMIT:
        raise ValueError("채점 패키지 크기 제한을 초과했습니다.")
    for name, data in assets.items():
        if sha256(evidence_png(data)).hexdigest() != IMAGE_NAME.fullmatch(name)[1]:
            raise ValueError("근거 이미지 해시가 일치하지 않습니다.")
    check_secret_text(manifest)
    return BlindPackage(manifest, MappingProxyType(dict(assets)))


@contextmanager
def atomic_zip(target: Path):
    with NamedTemporaryFile(dir=target.parent, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            yield archive
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(archive: ZipFile, name: str, value) -> None:
    archive.writestr(name, dumps(value).encode("utf-8"))


def write_blind(target: Path, package: BlindPackage) -> None:
    with atomic_zip(target) as archive:
        write_json(archive, "package.json", package.manifest)
        for name, data in package.assets.items():
            archive.writestr(name, data)


def read_blind(source: Path) -> BlindPackage:
    try:
        if source.stat().st_size > ARCHIVE_LIMIT + 1024 * 1024:
            raise ValueError("채점 ZIP 파일 크기 제한을 초과했습니다.")
        with ZipFile(source) as archive:
            items = archive.infolist()
            names = {item.filename for item in items}
            if (len(items) != len(names) or len(items) > 1 + len(QIDS) * MAX_IMAGES or "package.json" not in names
                    or sum(item.file_size for item in items) > ARCHIVE_LIMIT):
                raise ValueError("ZIP의 파일 수, 중복 이름 또는 압축 해제 크기가 올바르지 않습니다.")
            for item in items:
                is_manifest = item.filename == "package.json"
                if (item.orig_filename != item.filename or (not is_manifest and not IMAGE_NAME.fullmatch(item.filename))
                        or item.file_size > (JSON_LIMIT if is_manifest else IMAGE_LIMIT)
                        or item.flag_bits & 1 or item.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                        or ((item.external_attr >> 16) & 0o170000) not in (0, 0o100000)):
                    raise ValueError("ZIP에 허용되지 않은 파일 또는 압축 설정이 있습니다.")
            manifest = parse_json(archive.read("package.json"))
            assets = {name: archive.read(name) for name in names - {"package.json"}}
        return validate_blind(manifest, assets)
    except (BadZipFile, NotImplementedError, RuntimeError, TypeError, KeyError, OverflowError, RecursionError,
            ZlibError) as exc:
        raise ValueError("안전한 블라인드 패키지를 열 수 없습니다.") from exc


def session_image(folder: Path, value) -> Path | None:
    if not isinstance(value, str) or "\\" in value:
        return None
    name = PurePosixPath(value)
    if (name.is_absolute() or ".." in name.parts or len(name.parts) != 2
            or name.parts[0] not in {"frames", "raw_evidence"} or name.suffix.lower() not in {".jpg", ".jpeg", ".png"}):
        return None
    path = (folder / value).resolve()
    return path if path.is_relative_to(folder.resolve()) and path.is_file() else None


def _original_answer_map(run: dict) -> list[dict]:
    latest_attempt = {row["answer_id"]: row["record"].get("state")
                      for row in sorted(run["attempts"], key=lambda row: row["attempt_no"])}
    answers = []
    for row in run["conditions"]:
        failed = None
        if row["status"] == "saved":
            failed = False
        elif row["status"] == "failed" and latest_attempt.get(row["answer_id"]) == "failed":
            failed = True
        answers.append({**{key: row[key] for key in ("answer_id", "question_id", "condition_id")},
                        "generation_failed": failed})
    for row in run["hovie"]:
        failed = row["record"].get("failed")
        answers.append({
            "answer_id": row["answer_id"], "question_id": row["question_id"],
            "condition_id": "hovie", "variant": row["variant"],
            "generation_failed": failed if type(failed) is bool else None,
        })
    return answers


def write_original(target: Path, folder: Path, owner: str, evidence: dict[str, Evidence] | None = None,
                   *, require_note_ready=False) -> None:
    from session_analyzer.reader import read_session

    if owner not in TEAM:
        raise ValueError("강의 담당자를 지정하세요.")
    run = clean_settings(read_run(folder))
    collection = None
    metadata = folder / "metadata.db"
    if metadata.is_file():
        with TemporaryDirectory(prefix="clue-export-") as temporary:
            destination = Path(temporary)
            with connection(metadata, read_only=True) as source, connection(destination / metadata.name) as backup:
                source.execute("BEGIN")
                source.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
                source.backup(backup)
            collection = read_session(destination, run["run_id"])
        collection = clean_settings({k: v for k, v in collection.items() if k not in {"folder", "db_modified"}})
    check_secret_text(run)
    check_secret_text(collection)
    try:
        blind = build_blind(run, owner, evidence, require_note_ready=require_note_ready)
    except ValueError:
        blind = None  # incomplete source runs are valid backups
    answer_map = _original_answer_map(run)
    images = {row["image_path"] for key in ("frames", "question_frames")
              for row in (collection or {}).get("tables", {}).get(key, []) if row.get("image_path")}
    for item in run["questions"]:
        snapshot = item["snapshot"]
        for frame in [*snapshot.get("frames", []), *snapshot.get("raw", []), snapshot.get("submit_frame")]:
            if frame and frame.get("image_path"):
                images.add(frame["image_path"])
    for row in run["conditions"]:
        images.update(part["image"] for part in (row.get("input") or {}).get("parts", []) if "image" in part)
    with atomic_zip(target) as archive:
        missing = []
        for name in sorted(images):
            path = session_image(folder, name)
            if path is None:
                missing.append(name)
            else:
                archive.write(path, "session/" + name)
        write_json(archive, "evaluation.json", run)
        if collection is not None:
            write_json(archive, "session/collection.json", collection)
        common = None
        if blind is not None:
            common = {q["question_id"]: q["evidence"] for q in blind.questions}
            for name, data in blind.assets.items():
                archive.writestr(name, data)
        run_hash, collection_hash = digest(run), digest(collection)
        scoring_identity = blind.identity if blind is not None else None
        write_json(archive, "package.json", {
            "kind": ORIGINAL, "schema_version": SCHEMA, "package_id": uuid5(
                NAMESPACE_URL, f"{ORIGINAL}/{owner}/{run_hash}/{collection_hash}/{digest(scoring_identity)}/{digest(answer_map)}"
            ).hex,
            "run_id": run["run_id"], "owner_id": owner, "owner_name": TEAM[owner],
            "dataset_version": run["dataset"]["version"], "evaluation_hash": run_hash,
            "collection_hash": collection_hash if collection is not None else None,
            "answer_map": answer_map, "missing_media": missing,
            "scoring_package": scoring_identity, "common_evidence": common,
        })
