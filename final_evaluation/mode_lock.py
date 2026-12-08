"""Keep one process per evaluation mode and data directory."""

from PySide6.QtCore import QLockFile
from PySide6.QtWidgets import QMessageBox


def file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path))
    lock.setStaleLockTime(0)  # Retain valid long-running sessions and recover locks of dead processes.
    return lock


def mode_lock(data_dir, mode):
    return file_lock(data_dir / f".clue-{mode}.lock")


def show_mode(app, data_dir, mode, create_window):
    try:
        lock = mode_lock(data_dir, mode)
        if not lock.tryLock(0):
            if lock.error() == QLockFile.LockError.LockFailedError:
                QMessageBox.information(None, "CLUE 최종 평가", "동일한 자료 폴더에서 이 모드가 이미 실행 중입니다.")
                return 2
            raise OSError("모드 잠금 파일을 쓸 수 없습니다. 자료 폴더의 쓰기 권한을 확인하세요.")
    except OSError as exc:
        QMessageBox.warning(None, "CLUE 최종 평가", str(exc))
        return 1
    try:
        window = create_window()
        window.show()
        return app.exec()
    finally:
        lock.unlock()
