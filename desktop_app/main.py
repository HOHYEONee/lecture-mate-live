"""Launch the initial CLUE desktop application."""

from __future__ import annotations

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
    handler = RotatingFileHandler(root / "clue.log", maxBytes=2_000_000, backupCount=3,
                                  encoding="utf-8")
    handler.setFormatter(PrivateLogFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    log = logging.getLogger(__name__)
    log.info("application startup")
    try:
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from .controller import production_controller
        from .main_window import MainWindow

        load_project_environment(root)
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
