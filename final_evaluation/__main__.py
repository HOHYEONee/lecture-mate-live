"""Run with python -m final_evaluation from the CLUE repository."""

import argparse
import logging
from math import isfinite
from pathlib import Path
import sys

def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="CLUE Final Evaluation")
    parser.add_argument("--data-dir", type=Path, default=root / "evaluation_data")
    parser.add_argument("--launch-interval", type=float, default=1.0, metavar="SECONDS")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scoring", action="store_true", help="offline human blind scoring")
    modes.add_argument("--claude", action="store_true", help="manual Claude evaluation batch management")
    modes.add_argument("--analysis", action="store_true", help="offline integration, consensus and reporting")
    args = parser.parse_args(argv)
    if not isfinite(args.launch_interval) or args.launch_interval <= 0:
        parser.error("--launch-interval must be a positive, finite number")
    from PySide6.QtWidgets import QApplication
    from .mode_lock import show_mode

    data_dir = args.data_dir.resolve()

    if args.scoring or args.claude or args.analysis:
        app = QApplication([sys.argv[0]])
        app.setApplicationName("CLUE Scoring")
        if args.scoring:
            from .scoring.ui import HumanScoringPanel

            return show_mode(app, data_dir, "scoring", lambda: HumanScoringPanel(data_dir))
        elif args.claude:
            from .scoring.claude_ui import ClaudePanel

            return show_mode(app, data_dir, "claude", lambda: ClaudePanel(data_dir))
        else:
            from .analysis_mode.ui import AnalysisWindow

            app.setApplicationName("CLUE Analysis")
            return show_mode(app, data_dir, "analysis", lambda: AnalysisWindow(data_dir))

    from desktop_app.main import PrivateLogFormatter, configure_environment, ensure_standard_streams

    ensure_standard_streams()
    configure_environment(root)
    handler = logging.StreamHandler()
    handler.setFormatter(PrivateLogFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    from .window import EvaluationWindow

    app = QApplication([sys.argv[0]])
    app.setApplicationName("CLUE Final Evaluation")
    return show_mode(app, data_dir, "evaluation", lambda: EvaluationWindow(root, data_dir, args.launch_interval))


if __name__ == "__main__":
    raise SystemExit(main())
