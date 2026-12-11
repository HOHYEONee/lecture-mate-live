"""Launch the initial CLUE desktop application."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import struct
import sys
from importlib.metadata import PackageNotFoundError, version
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter

RUNTIME_PACKAGES = (
    "PySide6", "paddlepaddle-gpu", "paddlepaddle", "paddleocr", "paddlex",
    "faster-whisper", "ctranslate2", "torch", "transformers", "sentence-transformers",
    "huggingface-hub", "numpy", "opencv-contrib-python", "PyAudioWPatch", "openai",
)


class _NullDevice(io.FileIO):
    def isatty(self) -> bool:
        # Windows treats NUL as a character device even when no console is attached.
        return False


def ensure_standard_streams() -> tuple[str, ...]:
    """Supply text streams for pythonw without replacing redirected console streams."""
    replaced = []
    for name, mode in (("stdin", "r"), ("stdout", "w"), ("stderr", "w")):
        if getattr(sys, name) is None:
            setattr(sys, name, io.TextIOWrapper(_NullDevice(os.devnull, mode), encoding="utf-8"))
            replaced.append(name)
    return tuple(replaced)


def console_available() -> bool:
    if os.name == "nt":
        from ctypes import windll

        return bool(windll.kernel32.GetConsoleCP())
    return any(stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr))


def runtime_versions() -> str:
    installed = []
    for package in RUNTIME_PACKAGES:
        try:
            installed.append(f"{package}={version(package)}")
        except PackageNotFoundError:
            continue
    return " ".join(installed)


def load_project_environment(project_root: Path | None = None) -> None:
    from dotenv import load_dotenv

    root = project_root or Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env", override=False)


class PrivateLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for name, value in os.environ.items():
            if len(value) >= 6 and any(word in name.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
                text = text.replace(value, "[redacted]")
        text = re.sub(r"(?i)(bearer\s+)[\w.+/=-]+|\bsk-[\w-]+", "[redacted]", text)
        return text.replace(str(Path.home()), "[user-home]")


def configure_environment(root: Path, *, service_gpu: bool | None = None) -> None:
    load_project_environment(root)
    if "--service" in sys.argv[1:]:
        from .runtime import CPU_WHISPER, GPU_WHISPER, nvidia_gpus

        if service_gpu is None:
            service_gpu = bool(nvidia_gpus())
        os.environ.update(
            CLUE_EVALUATION_MODE="full", CLUE_FRAME_CLASSIFIER="auto" if service_gpu else "cpu",
            CLUE_ASR_DEVICE="auto" if service_gpu else "cpu",
            CLUE_ASR_MODEL=GPU_WHISPER if service_gpu else CPU_WHISPER,
            CLUE_ENABLE_AUDIO="1", CLUE_FAKE_LLM="0",
        )
    cache = root / ".cache"
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache / "paddlex"))
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))


def main() -> int:
    stream_fallbacks = ensure_standard_streams()
    started = perf_counter()
    root = Path(__file__).resolve().parents[1]
    if "--diagnose" in sys.argv[1:]:
        configure_environment(root)
        from .runtime import diagnostics

        print(json.dumps(diagnostics(), indent=2, ensure_ascii=True))
        return 0

    handler = RotatingFileHandler(root / "clue.log", maxBytes=2_000_000, backupCount=3,
                                  encoding="utf-8")
    formatter = PrivateLogFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    handler.setFormatter(formatter)
    handlers: list[logging.Handler] = [handler]
    if "stderr" not in stream_fallbacks:
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        handlers.insert(0, console)
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    log = logging.getLogger(__name__)
    try:
        from_launcher = "--launcher" in sys.argv[1:]
        service_gpu = None
        if from_launcher:
            # The VBS uses 10 for a full repair and 11 for a models-only repair.
            if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
                log.warning("installation check requires Python 3.12 x64, found %s", sys.version)
                return 10
            from .runtime import missing_service_packages, nvidia_gpus

            service_gpu = bool(nvidia_gpus())
            missing_packages = missing_service_packages(gpu=service_gpu)
            if missing_packages:
                log.warning("installation check found missing packages: %s", ", ".join(missing_packages))
                return 10

        configure_environment(root, service_gpu=service_gpu)
        if from_launcher:
            from .runtime import missing_service_models

            missing_models = missing_service_models(gpu=service_gpu)
            if missing_models:
                log.warning("installation check found missing models: %s", ", ".join(missing_models))
                return 11

        log.info("application startup")
        log.info("runtime interpreter=%s python=%s console_available=%s stream_fallbacks=%s",
                 sys.executable, sys.version.split()[0], console_available(),
                 ",".join(stream_fallbacks) or "none")
        log.info("runtime libraries %s", runtime_versions())

        from PySide6.QtCore import QThreadPool, QTimer
        from PySide6.QtWidgets import QApplication
        from .controller import production_controller
        from .main_window import MainWindow
        from .runtime import hardware_inventory
        from .workers import FunctionWorker

        app = QApplication(sys.argv)
        controller = production_controller()
        app.aboutToQuit.connect(controller.shutdown)
        window = MainWindow(controller)
        window.show()
        shown_at = perf_counter()
        log.info("application window_show_ms=%.1f", (shown_at - started) * 1000)

        def prepare_after_show() -> None:
            controller.prepare_models(shown_at=shown_at)

        QTimer.singleShot(0, prepare_after_show)
        QTimer.singleShot(0, window.show_first_run_tutorial)

        def report_hardware() -> None:
            inventory = hardware_inventory()
            for gpu in inventory["nvidia"]:
                memory = (
                    f" · VRAM 여유 {gpu['free_mib']}/{gpu['total_mib']} MiB"
                    if gpu["free_mib"] is not None and gpu["total_mib"] is not None else ""
                )
                controller.runtime_notice.emit(f"{gpu['name']} · 드라이버 {gpu['driver']}{memory}")
            if not inventory["nvidia"]:
                adapters = ", ".join(adapter["Name"] for adapter in inventory["adapters"] if adapter.get("Name"))
                device = "CPU 모드" if os.environ.get("CLUE_ASR_DEVICE") == "cpu" else "모델 준비 중 CUDA 호환성을 확인합니다."
                controller.runtime_notice.emit(f"{adapters or '그래픽 장치 정보 없음'} · {device}")

        hardware_worker = FunctionWorker("hardware", report_hardware)
        QThreadPool.globalInstance().start(hardware_worker)
        result = app.exec()
        log.info("application stopped exit_code=%d", result)
        return result
    except Exception:
        log.exception("CLUE application failed")
        raise
    finally:
        handler.flush()


if __name__ == "__main__":
    raise SystemExit(main())
