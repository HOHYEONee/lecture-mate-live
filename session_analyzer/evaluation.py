"""Offline final-evaluation results and the exact evidence used by each condition."""

from collections import defaultdict
from html import escape
import json
from pathlib import Path
import shutil
import sqlite3

from final_evaluation.storage import DB_NAME, LABELS, available_after_cutoff, read_run

from .analysis import image_file, redact


def export_final_evaluation(session: Path, output: Path, warnings: list[str]) -> bool:
    if not (session / DB_NAME).is_file():
        return False
    try:
        run = read_run(session)
    except (OSError, sqlite3.Error, ValueError, TypeError):
        warnings.append("최종 평가 DB를 열 수 없습니다. 수집 세션 보고서는 계속 확인할 수 있습니다.")
        return False

    copied: dict[str, str | None] = {}
    evidence = output / "evaluation_evidence"
    evidence.mkdir()
    groups = defaultdict(list)
    for row in run["conditions"]:
        groups[row["question_id"]].append(row)
        for part in (row["input"] or {}).get("parts", ()):
            relative = part.get("image")
            if relative is None:
                continue
            if relative not in copied:
                src = image_file(session, relative)
                copied[relative] = None
                if src is not None:
                    target = evidence / f"{len(copied):04d}{src.suffix.lower()}"
                    try:
                        shutil.copyfile(src, target)
                    except OSError:
                        warnings.append("최종 평가 사용 이미지 복사에 실패했습니다.")
                    else:
                        copied[relative] = target.relative_to(output).as_posix()
                else:
                    warnings.append("최종 평가에 사용한 원본 이미지가 누락되었습니다.")
            part["report_asset"] = copied[relative]
    sections = []
    for question in run["questions"]:
        snapshot = question["snapshot"]
        late = available_after_cutoff(snapshot, run["availability"])
        question["available_after_cutoff"] = late
        qid = question["question_id"]
        records = []
        for row in groups[qid]:
            prompt = row["input"] or {}
            result = row["result"] or {}
            images = []
            for part in prompt.get("parts", ()):
                if path := part.get("report_asset"):
                    images.append(f'<a href="{path}"><img width="152" loading="lazy"'
                                  f' src="{path}" alt="{escape(Path(part["image"]).stem)}"></a>')
            timings = []
            for key, label in (("first_response_ms", "첫 응답"), ("total_response_ms", "전체 응답"),
                               ("context_ms", "맥락 처리"), ("api_ms", "API 처리")):
                value = result.get(key)
                if value is not None:
                    timings.append(f"{label} {value:.1f}ms")
            context = [part["text"] for part in prompt.get("parts", ()) if "text" in part]
            records.append(f'<article class="panel"><h3>{escape(LABELS.get(row["condition_id"], row["condition_id"]))}'
                           f' · {escape(row["status"])}</h3><p>{"  /  ".join(timings)}</p>'
                           f'<pre style="white-space:pre-wrap">{escape(redact(result.get("answer") or ""))}</pre>'
                           f'<details><summary>사용한 맥락</summary>{" ".join(images)}'
                           f'<pre style="white-space:pre-wrap">{escape(redact(chr(10).join(context)))}</pre></details></article>')
        metadata = question["metadata"]
        sections.append(
            f'<section class="panel"><h2>{escape(qid)} · {escape(redact(metadata["question"]))}</h2>'
            f'<p>스냅샷 {escape(question["snapshot_id"])} · 마감 이후 사용 가능 {len(late)}건</p>'
            + "".join(records) + "</section>"
        )
    (output / "final_evaluation.json").write_text(
        json.dumps(redact(run), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output / "final_evaluation.html").write_text(
        '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" '
        'content="default-src \'none\'; style-src \'self\' \'unsafe-inline\'; img-src \'self\'; base-uri \'none\'">'
        '<title>CLUE 최종 평가</title><link rel="stylesheet" href="dashboard.css"></head>'
        '<body><main style="margin:2rem auto;max-width:1100px"><h1>CLUE 최종 평가</h1>'
        '<p><a href="index.html">수집 세션 분석</a> · <a href="final_evaluation.json">조건별 전체 기록 JSON</a></p>'
        + "".join(sections) + '</main></body></html>', encoding="utf-8"
    )
    return True
