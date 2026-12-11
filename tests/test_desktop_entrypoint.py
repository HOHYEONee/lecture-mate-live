"""Check desktop startup when Windows supplies no standard streams."""

import io
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from desktop_app import main as entrypoint
from desktop_app import runtime


class DesktopEntrypointTests(unittest.TestCase):
    def test_preserves_existing_streams_and_only_opens_missing_ones(self):
        stdin = io.StringIO("existing input")
        stderr = io.StringIO()
        with patch.multiple(sys, stdin=stdin, stdout=None, stderr=stderr):
            self.assertEqual(entrypoint.ensure_standard_streams(), ("stdout",))
            self.addCleanup(sys.stdout.close)
            self.assertIs(sys.stdin, stdin)
            self.assertIs(sys.stderr, stderr)
            self.assertFalse(sys.stdout.isatty())
            self.assertEqual(sys.stdout.write("모델 준비"), len("모델 준비"))
            self.assertEqual(entrypoint.ensure_standard_streams(), ())

    def test_launcher_requests_the_needed_repair_before_importing_qt(self):
        cases = (
            (["faster_whisper"], [], 10),
            ([], ["MiniLM"], 11),
        )
        for packages, models, expected in cases:
            with (
                self.subTest(expected=expected),
                patch.object(sys, "argv", ["desktop_app.main", "--service", "--launcher"]),
                patch.object(entrypoint.struct, "calcsize", return_value=8),
                patch.object(sys, "version_info", (3, 12)),
                patch.object(entrypoint, "RotatingFileHandler", return_value=Mock()),
                patch.object(entrypoint, "configure_environment") as configure,
                patch.object(runtime, "nvidia_gpus", return_value=[]),
                patch.object(runtime, "missing_service_packages", return_value=packages) as check_packages,
                patch.object(runtime, "missing_service_models", return_value=models) as check_models,
                patch.object(entrypoint.logging, "basicConfig"),
                patch.object(entrypoint.logging, "getLogger"),
            ):
                self.assertEqual(entrypoint.main(), expected)
                self.assertEqual(configure.called, not packages)
                self.assertEqual(check_models.called, not packages)
                check_packages.assert_called_once_with(gpu=False)
                if not packages:
                    check_models.assert_called_once_with(gpu=False)

    def test_service_selects_cpu_without_nvidia_and_keeps_gpu_profile_when_detected(self):
        for gpus, device, whisper in (([], "cpu", runtime.CPU_WHISPER),
                                      ([{"index": 0}], "auto", runtime.GPU_WHISPER)):
            with (
                self.subTest(device=device),
                patch.dict(os.environ),
                patch.object(sys, "argv", ["desktop_app.main", "--service"]),
                patch.object(entrypoint, "load_project_environment"),
                patch.object(runtime, "nvidia_gpus", return_value=gpus),
            ):
                entrypoint.configure_environment(Path.cwd())
                self.assertEqual(os.environ["CLUE_FRAME_CLASSIFIER"], device)
                self.assertEqual(os.environ["CLUE_ASR_DEVICE"], device)
                self.assertEqual(os.environ["CLUE_ASR_MODEL"], whisper)
                self.assertEqual(os.environ["CLUE_FAKE_LLM"], "0")

    def test_headless_startup_sets_streams_before_imports_and_logs_traceback(self):
        script = textwrap.dedent("""
            import builtins
            import sys
            from logging.handlers import RotatingFileHandler
            from pathlib import Path
            from types import SimpleNamespace

            log_path = Path(sys.argv[1])
            sys.argv = ["desktop_app.main"]
            sys.stdin = sys.stdout = sys.stderr = None
            original_import = builtins.__import__

            def check_import(name, *args, **kwargs):
                if name == "dotenv":
                    assert sys.stdin.read() == ""
                    assert not sys.stdout.isatty() and not sys.stderr.isatty()
                    sys.stdout.write("non-console library output")
                    sys.stderr.write("non-console library error")
                    return SimpleNamespace(load_dotenv=lambda *args, **kwargs: None)
                if name == "PySide6.QtCore":
                    raise RuntimeError("probe import failed")
                return original_import(name, *args, **kwargs)

            builtins.__import__ = check_import
            from desktop_app import main

            main.RotatingFileHandler = lambda path, **kwargs: RotatingFileHandler(log_path, **kwargs)
            try:
                main.main()
            except RuntimeError as error:
                assert str(error) == "probe import failed"
            else:
                raise AssertionError("expected the probe exception")
        """)
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "clue.log"
            result = subprocess.run(
                [sys.executable, "-c", script, str(log_path)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            log = log_path.read_text(encoding="utf-8")
            self.assertIn("runtime interpreter=", log)
            self.assertIn("console_available=", log)
            self.assertIn("stream_fallbacks=stdin,stdout,stderr", log)
            self.assertIn("runtime libraries ", log)
            self.assertIn("Traceback (most recent call last):", log)
            self.assertIn("RuntimeError: probe import failed", log)


if __name__ == "__main__":
    unittest.main()
