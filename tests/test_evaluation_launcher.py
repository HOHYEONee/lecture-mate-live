"""Windows bootstrap, local setup and mode process regressions."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PySide6.QtWidgets import QApplication, QMessageBox

from final_evaluation.mode_lock import mode_lock
from scripts import evaluation_environment as environment, evaluation_launcher
from scripts.evaluation_launch_files import installer_lock
from scripts.evaluation_launcher import Launcher, MODES, WINDOW_TITLE


ROOT = Path(__file__).resolve().parents[1]
OFFSCREEN = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1"}


class EnvironmentTests(unittest.TestCase):
    def test_common_dependencies_are_checked_without_traversing_optional_modes(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "common.txt").write_text("-c pins.txt\nPySide6>=6.6,<7\n", encoding="utf-8")
            (directory / "pins.txt").write_text("PySide6>=6.6,<7\nheavy==1\n", encoding="utf-8")
            packages = {
                "pyside6": SimpleNamespace(version="6.7", requires=[
                    "QtCore==6.7", 'heavy==1; extra == "extra"', 'WinHook==1; sys_platform == "win32"',
                ]),
                "qtcore": SimpleNamespace(version="6.6", requires=[]),
                "winhook": SimpleNamespace(version="1", requires=[]),
            }
            with patch.object(environment, "ROOT", directory), patch.object(environment, "distribution", side_effect=packages.get) as lookup:
                issues, ready = environment.package_issues("common.txt")
                self.assertTrue(ready)
                self.assertEqual(issues, ["QtCore 6.6 설치됨 · ==6.7 필요"])
                self.assertNotIn("heavy", [item.args[0] for item in lookup.call_args_list])
                packages["qtcore"] = None
                self.assertIn("QtCore ==6.7 설치 필요", environment.package_issues("common.txt")[0])
                packages["qtcore"] = SimpleNamespace(version="6.7", requires=[])
                self.assertEqual(environment.package_issues("common.txt"), ([], True))

    def test_runtime_checks_packages_before_models_and_leaves_offline_modes_independent(self):
        profile = environment.EvaluationProfile(False, False, "base", None)
        with (patch.object(environment, "common_status", return_value={"issues": []}),
              patch.object(environment, "configured_profile", return_value=profile),
              patch.object(environment, "package_issues", return_value=(["missing"], True)) as packages,
              patch.object(environment, "model_issues", return_value={"embedding": "MiniLM"}) as models,
              patch("desktop_app.runtime.require_nvidia_gpu") as gpu):
            self.assertEqual(environment.evaluation_status(), {"stage": "packages", "gpu": False, "issues": ["missing"]})
            packages.assert_called_with(environment.CPU)
            models.assert_not_called()
            gpu.assert_not_called()
            packages.return_value = [], True
            self.assertEqual(environment.evaluation_status(), {"stage": "models", "issues": ["MiniLM"]})
            models.return_value = {}
            self.assertEqual(environment.evaluation_status(), {"stage": "ready", "issues": []})

    def test_install_and_mode_locks_are_independent_and_released(self):
        with TemporaryDirectory(prefix="CLUE 잠금 ") as temporary:
            root = Path(temporary)
            with installer_lock(root):
                with self.assertRaises(OSError), installer_lock(root):
                    self.fail("A second installer acquired the lock")
            with installer_lock(root):
                pass
            scoring = mode_lock(root, "scoring")
            other_scoring = mode_lock(root, "scoring")
            claude = mode_lock(root, "claude")
            self.assertTrue(scoring.tryLock(0))
            self.assertFalse(other_scoring.tryLock(0))
            self.assertTrue(claude.tryLock(0))
            scoring.unlock()
            self.assertTrue(other_scoring.tryLock(0))
            claude.unlock()
            other_scoring.unlock()


@unittest.skipUnless(os.name == "nt", "Windows batch and installer")
class BootstrapTests(unittest.TestCase):
    def powershell(self, arguments, *, cwd=ROOT, env=OFFSCREEN, timeout=60, script=None):
        return subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", *arguments],
                              cwd=cwd, env=env, input=script, capture_output=True, timeout=timeout)

    def test_bootstrap_installs_once_then_launches_and_can_retry_after_failure(self):
        helper = ROOT / "scripts" / "windows-python.ps1"
        script = f"""
. '{helper}'
$script:count = 0
$script:events = [Collections.Generic.List[string]]::new()
$script:fail = $true
$probe = {{
  $script:events.Add('probe')
  if ($script:count -eq 0) {{ @{{issues=@('missing')}} }} else {{ @{{issues=@()}} }}
}}
$confirm = {{ $script:events.Add('prompt'); $true }}
$install = {{ $script:events.Add('install'); if($script:fail) {{ throw 'simulated failure' }}; $script:count++ }}
$launch = {{ $script:events.Add('launch') }}
try {{ Start-ClueEvaluation $probe $confirm $install $launch }} catch {{ $script:events.Add('failed') }}
$script:fail = $false
Start-ClueEvaluation $probe $confirm $install $launch
Start-ClueEvaluation $probe $confirm $install $launch
$script:count = 0
Start-ClueEvaluation $probe {{ $script:events.Add('declined'); $false }} $install $launch
$script:events -join ','
"""
        result = self.powershell(["-Command", script])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.decode().strip(),
                         "probe,prompt,install,failed,probe,prompt,install,probe,launch,probe,launch,probe,declined")

    @staticmethod
    def wheel(directory, name, version, modules):
        info = f"{name}-{version}.dist-info"
        files = {**modules, f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
                 f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
        files[f"{info}/RECORD"] = "".join(f"{path},,\n" for path in (*files, f"{info}/RECORD"))
        with ZipFile(directory / f"{name}-{version}-py3-none-any.whl", "w") as archive:
            for path, text in files.items():
                archive.writestr(path, text)

    def test_clean_venv_failure_retry_and_batch_ready_in_unicode_directory(self):
        """Use local stand-in wheels for setup. The Qt tests below use the real GUI."""
        with TemporaryDirectory(prefix="CLUE 평가 설치 ") as temporary:
            root = Path(temporary)
            (root / "scripts").mkdir()
            for relative in ("CLUE_Evaluation.bat", "requirements-evaluation-common-win-py312.txt",
                             "constraints-win-py312.txt", "scripts/setup-demo.ps1", "scripts/windows-python.ps1",
                             "scripts/launch-evaluation.ps1", "scripts/evaluation_environment.py"):
                shutil.copyfile(ROOT / relative, root / relative)
            (root / "scripts" / "evaluation_launcher.py").write_text(
                """from ctypes import Structure, byref, sizeof, windll, wintypes
import json
from pathlib import Path

class StartupInfo(Structure):
    _fields_ = [('cb', wintypes.DWORD),
                *[(name, wintypes.LPWSTR) for name in ('reserved', 'desktop', 'title')],
                *[(name, wintypes.DWORD) for name in ('x', 'y', 'width', 'height', 'cols', 'rows', 'fill', 'flags')],
                ('show_window', wintypes.WORD), ('reserved_size', wintypes.WORD), ('reserved_data', wintypes.LPVOID),
                *[(name, wintypes.HANDLE) for name in ('stdin', 'stdout', 'stderr')]]

info = StartupInfo(cb=sizeof(StartupInfo))
windll.kernel32.GetStartupInfoW(byref(info))
Path('gui-started.txt').write_text(json.dumps({
    'folder': str(Path.cwd()), 'starts_hidden': bool(info.flags & 1) and info.show_window == 0,
}), encoding='utf-8')
""", encoding="utf-8")
            wheels = root / "local wheels"
            wheels.mkdir()
            env = {**OFFSCREEN, "PIP_CONFIG_FILE": os.devnull, "PIP_NO_INDEX": "1", "PIP_FIND_LINKS": wheels.as_uri()}
            setup = ["-File", str(root / "scripts" / "setup-demo.ps1"), "-EvaluationCommon",
                     "-PythonExecutable", sys._base_executable]
            python = root / ".venv312" / "Scripts" / "python.exe"
            self.assertFalse(python.exists())
            failed = self.powershell(setup, env=env, cwd=root)
            self.assertNotEqual(failed.returncode, 0)
            self.assertTrue(python.is_file(), failed.stderr.decode("utf-8", errors="replace"))
            self.assertFalse((root / "gui-started.txt").exists())
            self.wheel(wheels, "PySide6", "6.7.0", {
                "PySide6/__init__.py": "from types import SimpleNamespace as N\nQtCore=N(QLockFile=object)\n"
                                      "QtWidgets=N(QApplication=object)\nQtSvg=N(QSvgGenerator=object)\n",
            })
            self.wheel(wheels, "python_dotenv", "1.2.4", {"dotenv/__init__.py": ""})
            repaired = self.powershell(setup, env=env, cwd=root)
            self.assertEqual(repaired.returncode, 0, (repaired.stdout + repaired.stderr).decode("utf-8", errors="replace"))
            check = subprocess.run([python, "-m", "scripts.evaluation_environment", "common"], cwd=root,
                                   env=env, capture_output=True, timeout=20, check=True)
            self.assertEqual(json.loads(check.stdout)["issues"], [])
            baseline = (root / ".venv312" / "pyvenv.cfg").stat().st_mtime_ns
            called = subprocess.run(["cmd.exe", "/d", "/c", str(root / "CLUE_Evaluation.bat")],
                                    cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=20)
            self.assertEqual(called.returncode, 0)
            marker = root / "gui-started.txt"
            deadline = monotonic() + 15
            while monotonic() < deadline and not marker.is_file():
                sleep(.1)
            self.assertTrue(marker.is_file())
            bootstrap_lock = root / ".cache" / "evaluation-launcher" / "bootstrap.lock"
            while True:
                try:
                    with bootstrap_lock.open("rb"):
                        break
                except PermissionError:
                    if monotonic() >= deadline:
                        self.fail("The bootstrap process did not release its lock.")
                    sleep(.1)
            started = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(Path(started["folder"]).resolve(), root.resolve())
            self.assertFalse(started["starts_hidden"])
            self.assertEqual((root / ".venv312" / "pyvenv.cfg").stat().st_mtime_ns, baseline)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.directory = TemporaryDirectory(prefix="CLUE 모드 선택 ")
        self.addCleanup(self.directory.cleanup)
        self.launcher = Launcher(Path(self.directory.name))
        self.addCleanup(self.launcher.close)

    def test_running_launcher_is_restored_from_its_qt_lock(self):
        lock = evaluation_launcher.file_lock(self.launcher.logs / "launcher.lock")
        self.assertTrue(lock.tryLock(0))
        try:
            with (patch.object(evaluation_launcher, "ROOT", self.launcher.root),
                  patch.object(evaluation_launcher, "QApplication", return_value=self.app),
                  patch.object(evaluation_launcher.logging, "basicConfig"),
                  patch.object(evaluation_launcher, "restore_windows_window", return_value=True) as restore,
                  patch.object(QMessageBox, "information") as message):
                self.assertEqual(evaluation_launcher.main(), 2)
                restore.assert_called_once_with(os.getpid(), WINDOW_TITLE)
                message.assert_not_called()
        finally:
            lock.unlock()

    def test_four_modes_launch_as_child_processes_and_same_mode_is_blocked(self):
        @contextmanager
        def available(_):
            yield

        child = SimpleNamespace(poll=lambda: None)
        with (patch("scripts.evaluation_launcher.installer_lock", side_effect=available),
              patch("scripts.evaluation_launcher.subprocess.Popen", return_value=child) as popen,
              patch.object(self.launcher, "check_evaluation") as check):
            self.launcher.buttons["evaluation"].click()
            check.assert_called_once()
            self.launcher.after_check('{"stage":"ready","issues":[]}')
            for mode in ("scoring", "claude", "analysis"):
                self.launcher.buttons[mode].click()
                self.launcher.select(mode)
            self.assertEqual(popen.call_count, 4)
            for call, (mode, (_, _, flags)) in zip(popen.call_args_list, MODES.items(), strict=True):
                self.assertEqual(call.args[0][1:], ["-m", "final_evaluation", *flags])
                self.assertEqual(call.kwargs["cwd"], self.launcher.root)
                if mode == "evaluation":
                    self.assertEqual(call.kwargs["env"]["HF_HUB_OFFLINE"], "1")
            lock = mode_lock(self.launcher.data_dir, "analysis")
            self.assertTrue(lock.tryLock(0))
            del self.launcher.children["analysis"]
            self.launcher.select("analysis")
            self.assertEqual(popen.call_count, 4)
            lock.unlock()

    def test_evaluation_setup_waits_for_consent_checks_again_and_stops_on_repeated_issues(self):
        package_result = json.dumps({"stage": "packages", "issues": ["torch"], "gpu": True})
        with (patch.object(self.launcher, "run_job") as run,
              patch.object(self.launcher, "check_evaluation") as check,
              patch.object(self.launcher, "launch") as launch,
              patch.object(QMessageBox, "question", side_effect=[QMessageBox.StandardButton.No,
                      QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Yes]) as approve):
            self.launcher.after_check(package_result)
            run.assert_not_called()
            self.launcher.after_check(package_result)
            self.assertIn("-EvaluationRuntime", run.call_args.args[1])
            self.launcher.after_install("")
            check.assert_called_once()
            self.launcher.after_check(package_result)
            self.assertEqual(approve.call_count, 2)
            self.launcher.after_check('{"stage":"models","issues":["MiniLM"]}')
            self.assertIn("prepare-models", run.call_args.args[1])
            launch.assert_not_called()
            self.launcher.after_check('{"stage":"ready","issues":[]}')
            launch.assert_called_once_with("evaluation")

    def test_actual_entry_points_open_and_offline_modes_require_no_models_or_keys(self):
        script = """
import importlib.abc
import sys
from unittest.mock import patch
from PySide6.QtWidgets import QApplication, QMessageBox
flags = sys.argv[2:]
if flags:
    class Offline(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in {"torch", "paddle", "rag", "openai", "audio_processing", "frame_processing"}:
                raise AssertionError(fullname)
    sys.meta_path.insert(0, Offline())
from final_evaluation.__main__ import main
def visible(app):
    print(next(window.windowTitle() for window in app.topLevelWidgets() if window.isVisible() and window.windowTitle()))
    return 0
with patch.object(QApplication, "exec", visible), patch.object(QMessageBox, "information"):
    raise SystemExit(main(["--data-dir", sys.argv[1], *flags]))
"""
        expected = ("Evaluation Mode", "인간 블라인드 채점", "Claude 독립 평가 관리", "최종 평가 분석")
        env = {**OFFSCREEN, "CLUE_FAKE_LLM": "1", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}
        for title, (_, _, flags) in zip(expected, MODES.values(), strict=True):
            with self.subTest(mode=title):
                result = subprocess.run([sys.executable, "-c", script, self.directory.name, *flags],
                                        cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(title, result.stdout)
        lock = mode_lock(Path(self.directory.name), "scoring")
        self.assertTrue(lock.tryLock(0))
        try:
            duplicate = subprocess.run([sys.executable, "-c", script, self.directory.name, "--scoring"],
                                       cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=20)
            self.assertEqual(duplicate.returncode, 2, duplicate.stderr)
            self.assertNotIn(expected[1], duplicate.stdout)
        finally:
            lock.unlock()


if __name__ == "__main__":
    unittest.main()
