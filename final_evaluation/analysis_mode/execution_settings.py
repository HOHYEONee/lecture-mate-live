"""Compare the settings recorded in STEP 1 evaluation.json."""

from dataclasses import dataclass
from pathlib import PureWindowsPath

from .. import CAPTURE_SIZE
from ..dataset import dumps


CAPTURE_REGION_SIZE = ("capture_region.width", "capture_region.height")
FIXED_CAPTURE_SETTINGS = {"capture_resolution": list(CAPTURE_SIZE), **dict(zip(CAPTURE_REGION_SIZE, CAPTURE_SIZE))}
EXPERIMENT_SETTINGS = {
    "답변 생성": ("llm.provider", "llm.model", "llm.reasoning_effort", "llm.image_detail",
                 "llm.max_output_tokens", "llm.timeout_s", "mock"),
    "코드": ("code_revision", "source_sha256"),
    "SSIM": ("capture.ssim_group_threshold", "capture.ssim_representative_threshold", "capture.ssim_max_side"),
    "RAG": ("rag_configured", "rag.embedding_model", "rag.reranker_model", "rag.chunking_mode",
            "rag.rrf_k", "rag.rerank_candidates", "rag.top_k"),
    "STT": ("audio.enabled", "audio.backend", "audio.transcriber", "audio.model", "audio.language",
            "audio.sample_rate", "audio.period_s", "audio.overlap_s", "audio.boundary_holdback_ms"),
    "캡처 및 맥락 선택": ("playback_speed", *FIXED_CAPTURE_SETTINGS,
                      "capture_fps", "capture.interval_s",
                      "capture.jpeg_quality", "capture.format", "capture.backend", "capture.store_every_frame",
                      "capture.window_capture", "capture.classifier.model", "prompt_style.time_style",
                      "prompt_style.plain_math", "max_frames", "transcript_window_ms", "frame_window_ms", "qa_pairs"),
    "전처리 및 실행": ("preprocess_s", "launch_interval_s"),
    "재시도": ("automatic_retries", "llm_max_attempts", "llm_retry_delay_s"),
}
ENVIRONMENT_SETTINGS = (
    "os", "python", "cpu", "logical_cpu_count", "hardware", "audio.device", "audio.device_index",
    "audio.compute_type", "capture.classifier.device", "capture.classifier.name", "capture.classifier.cuda",
    "code_worktree_dirty",
)
TIMING_LIMITATION = ("실행 환경 차이는 허용됩니다. 응답시간 차이에는 CPU/GPU, 드라이버 및 전사·프레임 처리 장치 "
                     "차이가 반영될 수 있습니다. 강의별 저장 환경과 함께 해석하세요.")
UNRECORDED = object()
OPTIONAL_POLICIES = {"llm.reasoning_effort", "llm.max_output_tokens", "audio.language", "rag.reranker_model",
                     "frame_window_ms", "transcript_window_ms", "qa_pairs"}


def _get(settings, path, default=None):
    value = settings
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def _display(value):
    return value if isinstance(value, str) else dumps(value) if value is not None else "N/A"


def _setting_identity(setting, value):
    if setting == "audio.model" and isinstance(value, str):
        folder = PureWindowsPath(value)
        # STEP 1 stores the installed path for the two bundled Whisper models.
        if folder.anchor and folder.parent.name.casefold() == "models" and folder.name in ("base", "large-v3-turbo"):
            return folder.name
    return value


@dataclass
class ExecutionAudit:
    settings: list
    environments: list
    issues: list
    ineligible_lectures: set


def audit_execution(lectures, *, synthetic=False):
    runs = {name: lecture.original["run"].get("settings") for name, lecture in lectures.items()}
    settings_rows, issues, ineligible = [], [], set()
    for group, paths in EXPERIMENT_SETTINGS.items():
        for path in paths:
            values = {name: _get(run, path, UNRECORDED) for name, run in runs.items()}
            recorded = {name: value for name, value in values.items()
                        if value is not UNRECORDED and (value is not None or path in OPTIONAL_POLICIES)}
            if path in FIXED_CAPTURE_SETTINGS:
                expected = FIXED_CAPTURE_SETTINGS[path]
                mismatched = {name for name, value in recorded.items() if value != expected}
                if mismatched:
                    observed = ", ".join(f"{name}={_display(recorded[name])}" for name in values if name in mismatched)
                    issues.append(f"캡처 해상도 불일치 · {path} · 기준 {_display(expected)} · {observed}")
            else:
                known = {dumps(_setting_identity(path, v)) for v in recorded.values()}
                mismatched = set(recorded) if len(known) > 1 else set()
                if mismatched:
                    observed = ", ".join(f"{name}={_display(recorded.get(name))}" for name in values)
                    issues.append(f"실행 설정 불일치 · {path} · {observed}")
            for name, value in values.items():
                status = "불일치" if name in mismatched else "N/A" if value is UNRECORDED or value is None else "기록됨"
                settings_rows.append({"lecture_id": name, "category": group, "setting": path,
                                      "value": None if value is UNRECORDED else value, "comparison": status})
            ineligible.update(mismatched)

    environments = []
    for name, run in runs.items():
        if _get(run, "capture_resolution") is None and any(_get(run, path) is None for path in CAPTURE_REGION_SIZE):
            ineligible.add(name)
            issues.append(f"{name} · 캡처 해상도 N/A · capture_resolution 또는 영역 가로·세로 기록 필요")
        mock = _get(run, "mock")
        fake = (mock is True or _get(run, "llm.provider") == "FakeLLM"
                or _get(run, "llm.model") in ("FakeLLM", "fake-llm"))
        if not synthetic and (fake or mock is not False):
            ineligible.add(name)
            reason = "모의 API 사용" if fake else "실측 API 사용 여부 N/A"
            issues.append(f"{name} · {reason} · 공식 평가 확정 불가")
        environments.append({"lecture_id": name, **{key: _get(run, key) for key in ENVIRONMENT_SETTINGS}})
    return ExecutionAudit(settings_rows, environments, issues, ineligible)
