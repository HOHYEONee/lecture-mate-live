"""Paths and Windows file sharing used by the evaluation launcher."""

from contextlib import contextmanager
from datetime import datetime
import os


def launcher_logs(root):
    folder = root / ".cache" / "evaluation-launcher"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def new_log(folder, label):
    return folder / f"{label}-{datetime.now():%Y%m%d-%H%M%S-%f}-{os.getpid()}.log"


def restore_windows_window(pid, title):
    """Show the matching window even if its first launch requested SW_HIDE."""
    if os.name != "nt" or pid <= 0:
        return False
    from ctypes import WINFUNCTYPE, WinDLL, byref, create_unicode_buffer, wintypes

    user = WinDLL("user32")
    callback_type = WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, wintypes.LPDWORD)
    user.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, wintypes.INT)
    user.IsIconic.argtypes = (wintypes.HWND,)
    user.ShowWindowAsync.argtypes = (wintypes.HWND, wintypes.INT)
    user.SetForegroundWindow.argtypes = (wintypes.HWND,)
    target = None

    @callback_type
    def find(hwnd, _):
        nonlocal target
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, byref(owner))
        text = create_unicode_buffer(len(title) + 2)
        if owner.value == pid and user.GetWindowTextW(hwnd, text, len(text)) and text.value == title:
            target = hwnd
            return False
        return True

    user.EnumWindows(find, 0)
    if target is None:
        return False
    if not user.ShowWindowAsync(target, 9 if user.IsIconic(target) else 5):  # SW_RESTORE / SW_SHOW
        return False
    user.SetForegroundWindow(target)
    return True


@contextmanager
def installer_lock(root):
    """Match the exclusive FileShare.None lock in setup-demo.ps1."""
    path = launcher_logs(root).parent / "setup.lock"
    if os.name == "nt":
        from ctypes import WinDLL, get_last_error, wintypes

        kernel = WinDLL("kernel32", use_last_error=True)
        open_file = kernel.CreateFileW
        open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                              wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        open_file.restype = wintypes.HANDLE
        close_file = kernel.CloseHandle
        close_file.argtypes = (wintypes.HANDLE,)
        file = open_file(str(path), 0x40000000, 0, None, 4, 0x80, None)
        if file == wintypes.HANDLE(-1).value:
            code = get_last_error()
            message = ("다른 CLUE 환경 설치가 진행 중입니다." if code in (32, 33) else
                       f"CLUE 설치 잠금에 접근할 수 없습니다 (Windows 오류 {code}). 폴더 권한을 확인하세요.")
            raise OSError(message)
        try:
            yield
        finally:
            close_file(file)
        return

    import fcntl

    with path.open("ab") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise OSError("다른 CLUE 환경 설치가 진행 중입니다.") from exc
        yield
