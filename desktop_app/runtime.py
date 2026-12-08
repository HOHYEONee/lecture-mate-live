"""Inspect host hardware and select the demo's independent inference devices."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import logging
import os
from pathlib import Path
import subprocess
import sys


GPU_WHISPER = "large-v3-turbo"
CPU_WHISPER = "base"
MODEL_ROOT = Path(__file__).resolve().parents[1] / "models"
PROBE_PREFIX = "CLUE_PROBE="
log = logging.getLogger(__name__)


def _command(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    environment.pop("OPENAI_API_KEY", None)
    return subprocess.run(
        args, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        env=environment,
    )


def nvidia_gpus() -> list[dict]:
    fields = "index,uuid,name,driver_version,memory.total,memory.free"
    try:
        result = _command([
            "nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits",
        ], timeout=4)
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    if result.returncode == 0:
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(row) == 6:
                index, uuid, name, driver, total, free = (field.strip() for field in row)
                gpus.append(dict(
                    index=int(index) if index.isdecimal() else None, uuid=uuid,
                    vendor="NVIDIA", name=name, driver=driver,
                    total_mib=int(total) if total.isdecimal() else None,
                    free_mib=int(free) if free.isdecimal() else None,
                ))
    return gpus


def hardware_inventory() -> dict:
    nvidia = nvidia_gpus()
    adapters = []
    if os.name == "nt":
        try:
            result = _command([
                "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,AdapterCompatibility,DriverVersion | ConvertTo-Json -Compress",
            ], timeout=6)
            if result.returncode == 0 and result.stdout.strip():
                values = json.loads(result.stdout)
                adapters = values if isinstance(values, list) else [values]
        except (OSError, ValueError, subprocess.TimeoutExpired):
            log.debug("Windows video adapter inventory unavailable", exc_info=True)
    return {"adapters": adapters, "nvidia": nvidia}


def has_model_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def local_whisper_model(name: str) -> Path:
    custom = Path(name).expanduser()
    under_project = MODEL_ROOT.parent / custom
    if name in {CPU_WHISPER, GPU_WHISPER}:
        model = MODEL_ROOT / name
    elif custom.is_dir():
        model = custom.resolve()
    elif under_project.is_dir() or custom.is_absolute():
        model = under_project
    else:
        model = MODEL_ROOT / custom
    required = ("config.json", "model.bin", "tokenizer.json")
    if not all(has_model_file(model / item) for item in required) or not (
        has_model_file(model / "vocabulary.txt") or has_model_file(model / "vocabulary.json")
    ):
        raise FileNotFoundError(f"Whisper 모델 파일이 없습니다: {model}")
    return model


def run_probe(kind: str, model: Path | None = None) -> dict:
    args = [sys.executable, "-m", "desktop_app.runtime_probe", kind]
    if model is not None:
        args.append(str(model))
    try:
        result = _command(args, timeout=90)
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "워밍업 검사 90초 제한 초과"}
    except OSError as exc:
        return {"ok": False, "reason": str(exc)}
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(PROBE_PREFIX) and result.returncode == 0:
            try:
                return json.loads(line[len(PROBE_PREFIX):])
            except ValueError:
                break
    details = result.stderr.strip().splitlines()
    suffix = f" · {details[-1][:280]}" if details else ""
    return {"ok": False, "reason": f"검사 프로세스 종료 코드 {result.returncode}{suffix}"}


def require_nvidia_gpu() -> None:
    if not nvidia_gpus():
        raise RuntimeError("호환되는 NVIDIA GPU를 찾지 못했습니다. CUDA 12.9를 지원하는 NVIDIA 드라이버를 설치한 뒤 다시 실행하세요.")


class AutoFrameClassifier:
    """Select a compatible classifier and keep it ready across sessions."""

    def __init__(self, notice, *, require_gpu: bool = False) -> None:
        self._notice = notice
        self._require_gpu = require_gpu
        self._classifier = None
        self._executor: ThreadPoolExecutor | None = None
        self.runtime_settings: dict = {}

    def prepare(self) -> None:
        if self._classifier is not None:
            return

        from frame_processing.classification import PlusLClassifier

        self._notice("프레임 GPU 호환성을 확인하는 중입니다.")
        probe = run_probe("frame")
        if probe["ok"]:
            try:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clue-paddle")
                self._classifier = self._call(PlusLClassifier, f"gpu:{probe['index']}")
            except Exception as exc:
                self.close()
                if self._require_gpu:
                    raise
                self._fallback(str(exc))
            else:
                self.runtime_settings = {
                    "device": f"gpu:{probe['index']}", "name": probe['name'],
                    "cuda": probe.get("cuda"), "model": "PP-DocLayout_plus-L",
                }
                self._notice(f"프레임 GPU · {probe['name']} · PP-DocLayout_plus-L")
        elif self._require_gpu:
            raise RuntimeError(f"GPU 프레임 분류 초기화 실패: {probe.get('reason')}")
        else:
            self._fallback(probe.get("reason"))

    def _fallback(self, reason: str | None) -> None:
        from frame_processing.experiments.heuristic import LayoutHeuristicClassifier

        log.warning("Frame GPU unavailable: %s", reason)
        self._classifier = LayoutHeuristicClassifier()
        self.runtime_settings = {"device": "cpu"}
        self._notice(f"프레임 CPU 호환 모드 · {reason}")

    def warm_up(self, width: int, height: int) -> None:
        self.prepare()
        warm_up = getattr(self._classifier, "warm_up", None)
        if callable(warm_up):
            try:
                self._call(warm_up, width, height)
            except Exception as exc:
                if self._require_gpu:
                    raise
                self.close()
                self._fallback(str(exc))

    def classify(self, bgr):
        return self._call(self._classifier.classify, bgr)

    def _call(self, function, *args):
        if self._executor is None:
            return function(*args)
        return self._executor.submit(function, *args).result()

    def _release_classifier(self) -> None:
        classifier, self._classifier = self._classifier, None
        close = getattr(classifier, "close", None)
        if close is not None:
            close()

    def close(self) -> None:
        try:
            self._call(self._release_classifier)
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None


def automatic_audio_options(gpu_model: str, notice, *, allow_cpu: bool = True):
    from audio_processing import AudioProcessor
    from audio_processing.backends import FasterWhisperTranscriber

    choices = [("asr-gpu", gpu_model)]
    if allow_cpu:
        choices.append(("asr-cpu", CPU_WHISPER))
    for kind, model_name in choices:
        try:
            model = local_whisper_model(model_name)
        except FileNotFoundError as exc:
            probe = {"ok": False, "reason": str(exc)}
        else:
            notice(f"음성 {model_name} 실행 환경을 확인하는 중입니다.")
            probe = run_probe(kind, model)
        if not probe["ok"]:
            if not allow_cpu:
                raise RuntimeError(f"Whisper GPU 초기화 실패: {probe['reason']}. NVIDIA 드라이버와 모델 설치를 확인하세요.")
            log.warning("%s unavailable: %s", kind, probe["reason"])
            notice(f"음성 {'GPU' if kind == 'asr-gpu' else 'CPU'} 사용 제한 · {probe['reason']}")
            continue
        device = "cuda" if kind == "asr-gpu" else "cpu"
        yield AudioProcessor(transcriber=FasterWhisperTranscriber(
            str(model), device=device, device_index=probe.get("index", 0),
            compute_type=probe["compute_type"], local_files_only=True, project_cuda_only=True,
        )), f"음성 {'GPU ' + str(probe.get('index', 0)) if device == 'cuda' else 'CPU'} · {model_name} · {probe['compute_type']}"


def missing_service_packages(*, gpu: bool = True) -> list[str]:
    from importlib.metadata import PackageNotFoundError, requires, version
    from importlib.util import find_spec

    # Check import availability without starting Qt, CUDA or any inference libraries.
    modules = (
        "PySide6", "markdown_it", "dotenv", "mss", "cv2", "numpy", "scipy",
        "av", "faster_whisper", "ctranslate2",
        "pyaudiowpatch", "kiwipiepy", "kiwipiepy_model", "openai", "torch",
        "sentence_transformers", "transformers", "huggingface_hub",
    )
    missing = [module for module in modules if find_spec(module) is None]
    if not gpu:
        return missing
    missing.extend(module for module in ("paddle", "paddleocr", "paddlex") if find_spec(module) is None)
    try:
        paddle_requirements = requires("paddlepaddle-gpu") or []
    except PackageNotFoundError:
        return [*missing, "paddlepaddle-gpu"]
    if "nvidia-cudnn-cu12==9.9.0.52" not in paddle_requirements:
        return [*missing, "paddlepaddle-gpu (cu129)"]
    for requirement in paddle_requirements:
        if requirement.startswith("nvidia-"):
            package, _, expected = requirement.partition("==")
            try:
                installed = version(package)
            except PackageNotFoundError:
                installed = None
            if installed != expected:
                missing.append(requirement)
    return missing


def missing_service_models(*, gpu: bool = True) -> list[str]:
    from frame_processing.classification import DEFAULT_MODEL_DIR, MODEL_FILES
    from rag.embeddings import default_embedding_is_ready

    missing = []
    whisper = GPU_WHISPER if gpu else CPU_WHISPER
    try:
        local_whisper_model(whisper)
    except FileNotFoundError:
        missing.append(f"Whisper {whisper}")
    if gpu:
        missing.extend(str(DEFAULT_MODEL_DIR / name) for name in MODEL_FILES
                       if not has_model_file(DEFAULT_MODEL_DIR / name))
    if not default_embedding_is_ready():
        missing.append("MiniLM")
    return missing


def diagnostics() -> dict:
    from importlib.util import find_spec

    from frame_processing.classification import DEFAULT_MODEL_DIR, MODEL_DIR_ENV, MODEL_FILES
    from rag.embeddings import default_embedding_is_ready

    result = hardware_inventory()
    frame_path = Path(os.environ.get(MODEL_DIR_ENV) or DEFAULT_MODEL_DIR)
    result["packages"] = {name: find_spec(name) is not None for name in
                          ("paddle", "paddleocr", "ctranslate2", "faster_whisper", "torch", "openai", "pyaudiowpatch")}
    result["frame_model_missing"] = [name for name in MODEL_FILES if not has_model_file(frame_path / name)]
    result["embedding_model_ready"] = (
        find_spec("huggingface_hub") is not None and default_embedding_is_ready()
    )
    result["frame"] = run_probe("frame")
    for kind, name in (("asr-gpu", os.environ.get("CLUE_ASR_MODEL") or GPU_WHISPER),
                       ("asr-cpu", CPU_WHISPER)):
        try:
            model = local_whisper_model(name)
        except FileNotFoundError as exc:
            result[kind] = {"ok": False, "reason": str(exc)}
        else:
            result[kind] = run_probe(kind, model)
    result["real_qa_key_configured"] = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    return result
