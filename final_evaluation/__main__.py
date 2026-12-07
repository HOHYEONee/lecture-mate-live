"""Run with python -m final_evaluation from the CLUE repository."""

import argparse
import logging
from math import isfinite
from pathlib import Path
import sys

from desktop_app.main import PrivateLogFormatter, configure_environment, ensure_standard_streams


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="CLUE Final Evaluation · STEP 1")
    parser.add_argument("--data-dir", type=Path, default=root / "evaluation_data")
    parser.add_argument("--launch-interval", type=float, default=1.0, metavar="SECONDS")
    args = parser.parse_args(argv)
    if not isfinite(args.launch_interval) or args.launch_interval <= 0:
        parser.error("--launch-interval must be a positive, finite number")
    ensure_standard_streams()
    configure_environment(root)
    handler = logging.StreamHandler()
    handler.setFormatter(PrivateLogFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    from PySide6.QtWidgets import QApplication

    from .window import EvaluationWindow

    app = QApplication([sys.argv[0]])
    app.setApplicationName("CLUE Final Evaluation")
    window = EvaluationWindow(root, args.data_dir.resolve(), args.launch_interval)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
