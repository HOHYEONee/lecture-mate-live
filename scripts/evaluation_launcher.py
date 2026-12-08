"""Windows mode selector for the existing final_evaluation entry points."""

from functools import partial
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

from PySide6.QtCore import QProcess, QTimer, QUrl, Qt
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QGridLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from final_evaluation.mode_lock import file_lock, mode_lock
from .evaluation_launch_files import installer_lock, launcher_logs, new_log, restore_windows_window

ROOT = Path(__file__).resolve().parents[1]
WINDOW_TITLE = "CLUE 최종 평가"
MODES = {
    "evaluation": ("Evaluation Mode", "강의 평가 실행", ()),
    "scoring": ("Scoring Mode", "인간 블라인드 채점", ("--scoring",)),
    "claude": ("Claude Evaluation Mode", "Claude 교차 평가", ("--claude",)),
    "analysis": ("Analysis Mode", "결과 통합 및 분석", ("--analysis",)),
}

log = logging.getLogger(__name__)


class Launcher(QWidget):
    def __init__(self, root=ROOT):
        super().__init__()
        self.root = root
        self.data_dir = (root / "evaluation_data").resolve()
        self.logs = launcher_logs(root)
        self.python = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)
        self.pythonw = Path(sys.executable).with_name("pythonw.exe") if os.name == "nt" else self.python
        self.children = {}
        self.job = None
        self.attempted = set()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(650, 400)
        layout = QVBoxLayout(self)
        title = QLabel("CLUE 최종 평가")
        font = title.font()
        font.setPointSize(20)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)

        grid = QGridLayout()
        self.buttons = {}
        for index, (mode, (name, purpose, _)) in enumerate(MODES.items()):
            button = QPushButton(f"{name}\n{purpose}")
            button.setMinimumHeight(62)
            button.clicked.connect(partial(self.select, mode))
            grid.addWidget(button, index // 2, index % 2)
            self.buttons[mode] = button
        layout.addLayout(grid)
        self.status = QLabel("실행할 모드를 선택하세요.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.document().setMaximumBlockCount(150)
        self.output.hide()
        layout.addWidget(self.output)
        layout.addStretch()
        log_btn = QPushButton("로그 폴더 열기")
        log_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.logs))))
        layout.addWidget(log_btn, alignment=Qt.AlignmentFlag.AlignRight)
        timer = QTimer(self, interval=750)
        timer.timeout.connect(self.reap)
        timer.start()

    def reap(self):
        for mode, (process, path) in list(self.children.items()):
            code = process.poll()
            if code is not None:
                del self.children[mode]
                self.refresh_buttons()
                if not self.job:
                    if code == 0:
                        self.status.setText(f"{MODES[mode][0]} 종료")
                    elif code != 2:
                        self.status.setText(f"{MODES[mode][0]} 종료 코드 {code}. 실행 로그를 확인하세요.\n{path}")

    def refresh_buttons(self):
        for mode, button in self.buttons.items():
            title, purpose, _ = MODES[mode]
            button.setText(f"{title}\n{'실행 중' if mode in self.children else purpose}")
            button.setEnabled(not self.job and mode not in self.children)

    def select(self, mode):
        self.reap()
        if self.job or mode in self.children:
            return
        try:
            lock = mode_lock(self.data_dir, mode)
            if not lock.tryLock(0):
                self.status.setText(f"{MODES[mode][0]}이 이미 실행 중이거나 자료 폴더를 잠글 수 없습니다.")
                return
            lock.unlock()
            if mode == "evaluation":
                with installer_lock(self.root):
                    self.attempted.clear()
                    self.check_evaluation()
            else:
                self.launch(mode)
        except OSError as exc:
            self.status.setText(str(exc))

    def launch(self, mode):
        path = new_log(self.logs, mode)
        args = [str(self.pythonw), "-m", "final_evaluation", *MODES[mode][2]]
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        if mode == "evaluation":
            # Approved downloads are prepared before launch. Runtime model loading uses the local cache.
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        with installer_lock(self.root), path.open("wb") as stream:
            process = subprocess.Popen(args, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT)
        self.children[mode] = process, path
        self.status.setText(f"{MODES[mode][0]}을 실행했습니다.")
        self.refresh_buttons()

    def check_evaluation(self):
        self.status.setText("실측용 패키지와 로컬 모델을 확인 중입니다.")
        self.run_job(self.python, ["-m", "scripts.evaluation_environment", "evaluation"], "preflight",
                     self.after_check, show_output=False)

    def after_check(self, response):
        try:
            result = json.loads(response)
            stage = result["stage"]
            problems = result["issues"]
            if stage == "ready":
                self.launch("evaluation")
                return
            details = "\n".join(problems)
            if stage == "blocked":
                self.status.setText(details)
                return
            if stage not in {"packages", "models"}:
                raise ValueError("알 수 없는 환경 검사 결과입니다.")
            if stage in self.attempted:
                self.status.setText("설치 후 환경 검사를 통과하지 못했습니다. 로그를 확인하고 다시 시도하세요.\n" + details)
                return
            title = "실측용 패키지 설치" if stage == "packages" else "실측용 모델 다운로드"
            intro = ("기존 고정 의존성을 사용합니다. 패키지나 모델을 내려받는 데 인터넷과 디스크 여유 공간이 필요합니다."
                     if stage == "packages" else "다음 로컬 모델을 준비합니다. 기존에 준비된 가중치는 재사용합니다.")
            if QMessageBox.question(self, title, f"{intro}\n\n{details}\n\n진행할까요?") != QMessageBox.StandardButton.Yes:
                self.status.setText("환경 설치를 취소했습니다. 다른 평가 모드를 실행할 수 있습니다.")
                return
            self.attempted.add(stage)
            self.output.clear()
            self.output.show()
            self.status.setText(f"{title} 중입니다. 이 작업이 끝나면 Evaluation Mode가 실행됩니다.")
            if stage == "packages":
                transcript = new_log(self.logs, "runtime-transcript")
                args = ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self.root / "scripts" / "setup-demo.ps1"),
                        "-EvaluationRuntime", "-FromLauncher", "-LogPath", str(transcript)]
                if not result["gpu"]:
                    args.append("-CpuOnly")
                self.run_job("powershell.exe", args, stage, self.after_install)
            else:
                self.run_job(self.python, ["-u", "-m", "scripts.evaluation_environment", "prepare-models"],
                             stage, self.after_install)
        except (OSError, ValueError, KeyError) as exc:
            self.status.setText(f"Evaluation Mode를 실행하지 못했습니다. 로그를 확인하세요.\n{exc}")

    def after_install(self, _):
        self.check_evaluation()

    def run_job(self, program, args, label, success, *, show_output=True):
        job = QProcess(self)
        job.setWorkingDirectory(str(self.root))
        path = new_log(self.logs, label)
        stdout = bytearray()
        self.job = job
        self.refresh_buttons()

        def read(channel):
            reader = job.readAllStandardOutput if channel == "out" else job.readAllStandardError
            data = bytes(reader())
            if data:
                with path.open("ab") as stream:
                    stream.write(data)
                if show_output:
                    self.output.moveCursor(QTextCursor.MoveOperation.End)
                    self.output.insertPlainText(data.decode("utf-8", errors="replace"))
                elif channel == "out":
                    stdout.extend(data)

        def finish(code, state):
            read("out")
            read("err")
            self.job = None
            job.deleteLater()
            self.refresh_buttons()
            if code == 0 and state == QProcess.ExitStatus.NormalExit:
                success(stdout.decode("utf-8", errors="replace"))
            else:
                self.status.setText(f"환경 구성이 중단됐습니다 ({code}). 로그에서 Python·드라이버·네트워크·"
                                    f"디스크 상태를 확인한 뒤 다시 선택하세요.\n{path}")

        def start_failed(error):
            if error == QProcess.ProcessError.FailedToStart:
                with path.open("ab") as stream:
                    stream.write(job.errorString().encode("utf-8"))
                finish(-1, QProcess.ExitStatus.CrashExit)

        job.readyReadStandardOutput.connect(lambda: read("out"))
        job.readyReadStandardError.connect(lambda: read("err"))
        job.finished.connect(finish)
        job.errorOccurred.connect(start_failed)
        job.start(str(program), args)

    def closeEvent(self, event):
        if self.job:
            self.status.setText("환경 확인 또는 설치가 진행 중입니다. 작업이 끝난 뒤 닫으세요.")
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    logs = launcher_logs(ROOT)
    logging.basicConfig(filename=new_log(logs, "launcher"), encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    app = QApplication([sys.argv[0]])
    app.setApplicationName("CLUE Evaluation Launcher")
    lock = file_lock(logs / "launcher.lock")
    if not lock.tryLock(0):
        info = lock.getLockInfo()
        pid = info[-3] if info else 0
        if restore_windows_window(pid, WINDOW_TITLE):
            log.info("Restored the existing evaluation launcher (PID %d).", pid)
        else:
            QMessageBox.information(None, WINDOW_TITLE, "평가 런처가 이미 열려 있거나 로그 폴더를 잠글 수 없습니다.")
        return 2
    try:
        window = Launcher()
        window.show()
        return app.exec()
    except Exception:
        log.exception("Evaluation launcher startup failed")
        QMessageBox.warning(None, "CLUE 최종 평가", f"런처를 실행하지 못했습니다. 로그를 확인하세요.\n{logs}")
        return 1
    finally:
        lock.unlock()


if __name__ == "__main__":
    raise SystemExit(main())
