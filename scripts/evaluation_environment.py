"""Inspect or prepare the configured Windows evaluation environment."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution, requires, version
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMON = "requirements-evaluation-common-win-py312.txt"
FULL = "requirements-integration-win-py312.txt"
CPU = "requirements-integration-cpu-win-py312.txt"


def requirement_files(path, *, constrained=False):
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.partition("#")[0].strip()
        if line.startswith(("-c ", "-r ")):
            yield from requirement_files(path.parent / line[3:], constrained=constrained or line.startswith("-c"))
        elif line:
            yield line, constrained


def package_issues(profile):
    """Check the selected requirements and their installed dependency closure."""
    try:
        from pip._vendor.packaging.requirements import Requirement
        from pip._vendor.packaging.utils import canonicalize_name
    except ImportError:
        return ["pip을 복구해야 합니다."], False

    constraints = defaultdict(list)
    queue = deque()
    for line, constrained in requirement_files(ROOT / profile):
        req = Requirement(line)
        if req.marker and not req.marker.evaluate():
            continue
        if constrained:
            constraints[canonicalize_name(req.name)].append(req)
        else:
            queue.append(req)

    @cache
    def installed(name):
        try:
            return distribution(name)
        except PackageNotFoundError:
            return None

    issues, checked, dependencies = set(), set(), set()
    while queue:
        req = queue.popleft()
        if str(req) in checked:
            continue
        checked.add(str(req))
        name = canonicalize_name(req.name)
        dist = installed(name)
        if dist is None or not dist.version:
            issues.add(f"{req.name} {req.specifier} 설치 필요".replace("  ", " "))
            continue
        for rule in (req, *constraints[name]):
            if not rule.specifier.contains(dist.version, prereleases=True):
                issues.add(f"{req.name} {dist.version} 설치됨 · {rule.specifier} 필요")
        for extra in ("", *sorted(req.extras)):
            if (name, extra) in dependencies:
                continue
            dependencies.add((name, extra))
            for line in dist.requires or ():
                dep = Requirement(line)
                if dep.marker is None or dep.marker.evaluate({"extra": extra}):
                    queue.append(dep)
    return sorted(issues), True


def common_status():
    issues, pip_ready = package_issues(COMMON)
    qt_failure = False
    if not issues:
        try:
            from PySide6 import QtCore, QtSvg, QtWidgets
            if not (QtCore.QLockFile and QtWidgets.QApplication and QtSvg.QSvgGenerator):
                raise ImportError("QtCore/QtWidgets/QtSvg")
        except (ImportError, OSError) as exc:
            issues.append(f"PySide6 실행 파일 검사 실패 · {exc}")
            qt_failure = True
    return {"issues": issues, "repair_qt": qt_failure, "pip_ready": pip_ready}


def compatible_paddle():
    try:
        return (version("paddlepaddle-gpu") == "3.3.1"
                and "nvidia-cudnn-cu12==9.9.0.52" in (requires("paddlepaddle-gpu") or ()))
    except PackageNotFoundError:
        return False


def enabled(name, default="0"):
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class EvaluationProfile:
    gpu_frames: bool
    gpu_audio: bool
    whisper: str | None
    reranker_device: str | None

    @property
    def gpu(self):
        return self.gpu_frames or self.gpu_audio


def configured_profile():
    from desktop_app.main import configure_environment
    from desktop_app.runtime import CPU_WHISPER, GPU_WHISPER

    configure_environment(ROOT)
    frame = os.environ.get("CLUE_FRAME_CLASSIFIER", "auto").strip().lower()
    audio = os.environ.get("CLUE_ASR_DEVICE", "auto").strip().lower()
    if frame not in {"auto", "gpu", "cpu"}:
        raise ValueError("CLUE_FRAME_CLASSIFIER 설정을 auto, gpu, cpu 중 하나로 확인하세요.")
    if audio not in {"auto", "cuda", "cpu"}:
        raise ValueError("CLUE_ASR_DEVICE 설정을 auto, cuda, cpu 중 하나로 확인하세요.")
    audio_enabled = enabled("CLUE_ENABLE_AUDIO", "1")
    whisper = os.environ.get("CLUE_ASR_MODEL") or (CPU_WHISPER if audio == "cpu" else GPU_WHISPER)
    reranker = os.environ.get("CLUE_RERANKER_DEVICE", "cpu") if enabled("CLUE_USE_KO_RERANKER") else None
    if reranker and reranker.lower().startswith("cuda"):
        raise ValueError("기본 Windows PyTorch CPU 환경은 CUDA 재정렬을 지원하지 않습니다. CLUE_RERANKER_DEVICE를 확인하세요.")
    return EvaluationProfile(frame != "cpu", audio_enabled and audio != "cpu",
                             whisper if audio_enabled else None, reranker)


def model_issues(profile):
    from desktop_app.runtime import has_model_file, local_whisper_model
    from frame_processing.classification import DEFAULT_MODEL_DIR, MODEL_DIR_ENV, MODEL_FILES
    from rag.embeddings import default_embedding_is_ready
    from scripts.prepare_demo_models import WHISPER_CHECKPOINTS

    missing = {}
    if profile.whisper:
        try:
            local_whisper_model(profile.whisper)
        except FileNotFoundError as exc:
            if profile.whisper not in WHISPER_CHECKPOINTS:
                raise ValueError("CLUE_ASR_MODEL에 지정한 로컬 Whisper 모델 파일을 확인하세요.") from exc
            missing["whisper"] = f"Whisper {profile.whisper}"
    if profile.gpu_frames:
        frame_dir = Path(os.environ.get(MODEL_DIR_ENV) or DEFAULT_MODEL_DIR)
        if not all(has_model_file(frame_dir / name) for name in MODEL_FILES):
            if frame_dir.resolve() != DEFAULT_MODEL_DIR:
                raise ValueError("CLUE_FRAME_MODEL_DIR에 지정한 PP-DocLayout 가중치 폴더를 확인하세요.")
            missing["frame"] = "PP-DocLayout_plus-L"
    if not default_embedding_is_ready():
        missing["embedding"] = "MiniLM"
    if profile.reranker_device is not None and not reranker_is_ready():
        missing["reranker"] = "Ko-Reranker"
    return missing


def reranker_is_ready():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from rag.reranker import KoReranker

    model = KoReranker()
    try:
        folder = Path(snapshot_download(model.model_name, cache_dir=model.cache_folder, local_files_only=True))
    except LocalEntryNotFoundError:
        return False
    mandatory = (folder / "config.json", folder / "model.safetensors")
    tokenizer = (folder / "tokenizer.json", folder / "vocab.txt")
    return (all(p.is_file() and p.stat().st_size for p in mandatory)
            and any(p.is_file() and p.stat().st_size for p in tokenizer))


def evaluation_status():
    from desktop_app.runtime import missing_service_packages, require_nvidia_gpu

    common = common_status()
    if common["issues"]:
        return {"stage": "blocked", "issues": common["issues"] + ["CLUE_Evaluation.bat을 다시 실행해 공통 환경을 복구하세요."]}
    profile = configured_profile()
    if profile.gpu:
        require_nvidia_gpu()
    issues, _ = package_issues(FULL if profile.gpu else CPU)
    if profile.gpu:
        issues.extend(f"{name} 확인 필요" for name in missing_service_packages())
    if issues:
        return {"stage": "packages", "issues": sorted(set(issues)), "gpu": profile.gpu}
    missing = model_issues(profile)
    if missing:
        return {"stage": "models", "issues": list(missing.values())}
    return {"stage": "ready", "issues": []}


def prepare_evaluation_models():
    from scripts.prepare_demo_models import prepare_embedding, prepare_frame_model, prepare_whisper
    from rag.reranker import KoReranker

    profile = configured_profile()
    missing = model_issues(profile)
    if "whisper" in missing:
        prepare_whisper(profile.whisper)
    if "frame" in missing:
        prepare_frame_model()
    if "embedding" in missing:
        prepare_embedding()
    if "reranker" in missing:
        print("Ko-Reranker 가중치를 준비합니다.", flush=True)
        KoReranker(device=profile.reranker_device).prepare()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("common", "evaluation", "paddle", "prepare-models"))
    action = parser.parse_args(argv).action
    if action == "paddle":
        return 0 if compatible_paddle() else 1
    try:
        if action == "prepare-models":
            # The same installer lock is used by PowerShell and released by Windows on process exit.
            from .evaluation_launch_files import installer_lock

            with installer_lock(ROOT):
                prepare_evaluation_models()
        else:
            status = common_status() if action == "common" else evaluation_status()
            print(json.dumps(status))
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        if action == "evaluation":
            print(json.dumps({"stage": "blocked", "issues": [str(exc) or type(exc).__name__]}))
        else:
            print(f"평가 환경 확인 또는 구성 실패 · {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
