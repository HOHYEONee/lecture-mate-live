"""Launch the initial CLUE desktop application."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv


def load_project_environment(project_root: Path | None = None) -> None:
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


def main() -> int:
    started = perf_counter()
    root = Path(__file__).resolve().parents[1]
    load_project_environment(root)
    if "--service" in sys.argv[1:]:
        os.environ.update(
            CLUE_EVALUATION_MODE="full", CLUE_FRAME_CLASSIFIER="auto",
            CLUE_ASR_DEVICE="auto", CLUE_ASR_MODEL="large-v3-turbo",
            CLUE_ENABLE_AUDIO="1", CLUE_FAKE_LLM="0",
        )
    cache = root / ".cache"
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache / "paddlex"))
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    if "--diagnose" in sys.argv[1:]:
        from .runtime import diagnostics

        print(json.dumps(diagnostics(), indent=2, ensure_ascii=True))
        return 0

    handler = RotatingFileHandler(root / "clue.log", maxBytes=2_000_000, backupCount=3,
                                  encoding="utf-8")
    formatter = PrivateLogFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    handler.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=[console, handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    log = logging.getLogger(__name__)
    log.info("application startup")
    try:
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
                controller.runtime_notice.emit(f"{adapters or '그래픽 장치 정보 없음'} · 모델 준비 중 CUDA 호환성을 확인합니다.")

        hardware_worker = FunctionWorker("hardware", report_hardware)
        QThreadPool.globalInstance().start(hardware_worker)
        result = app.exec()
        log.info("application stopped exit_code=%d", result)
        return result
    except Exception:
        logging.getLogger(__name__).exception("CLUE application failed")
        raise
    finally:
        handler.flush()


if __name__ == "__main__":
    raise SystemExit(main())
