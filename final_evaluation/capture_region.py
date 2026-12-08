"""Place and capture a fixed rectangle in physical screen pixels."""

import ctypes
from ctypes import wintypes
from math import ceil
import os

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QLabel, QWidget

from desktop_app.region_selector import RegionSelector
from frame_processing.capture import MSSCapture
from interface_spec.contracts import CaptureRegion

from . import CAPTURE_SIZE

WIDTH, HEIGHT = CAPTURE_SIZE
SIZE_LABEL = f"{WIDTH}×{HEIGHT}"
BORDER, HANDLE_WIDTH, HANDLE_HEIGHT = 3, 104, 26


def fixed_region(x: int, y: int, bounds: tuple[int, int, int, int]) -> CaptureRegion:
    left, top, right, bottom = bounds
    if right - left < WIDTH or bottom - top < HEIGHT:
        raise ValueError(f"{SIZE_LABEL} 실제 픽셀 영역을 배치할 수 있는 모니터가 필요합니다.")
    return CaptureRegion(max(left, min(x - WIDTH // 2, right - WIDTH)),
                         max(top, min(y - HEIGHT // 2, bottom - HEIGHT)), WIDTH, HEIGHT)


def monitor_at(x: int, y: int, monitors) -> tuple[int, int, int, int]:
    for bounds in monitors:
        left, top, right, bottom = bounds
        if left <= x < right and top <= y < bottom:
            return bounds
    raise ValueError("마우스가 있는 모니터의 실제 픽셀 좌표를 확인할 수 없습니다.")


def native_desktop() -> bool:
    return os.name == "nt" and QGuiApplication.platformName() == "windows"


def monitor_bounds():
    if native_desktop():
        return tuple(RegionSelector._load_physical_monitor_rects().values())
    return tuple(widget_rect(screen.geometry(), screen.devicePixelRatio()) for screen in QGuiApplication.screens())


def widget_rect(rect, scale: float) -> tuple[int, int, int, int]:
    return tuple(round(value * scale) for value in (rect.x(), rect.y(), rect.x() + rect.width(),
                                                    rect.y() + rect.height()))


def cursor_position() -> tuple[int, int]:
    if native_desktop():
        point = wintypes.POINT()
        get_cursor = ctypes.windll.user32.GetPhysicalCursorPos
        get_cursor.argtypes = [ctypes.POINTER(wintypes.POINT)]
        if not get_cursor(ctypes.byref(point)):
            raise OSError("Windows 마우스의 실제 픽셀 좌표를 확인할 수 없습니다.")
        return point.x, point.y
    point = QCursor.pos()
    screen = QGuiApplication.screenAt(point) or QGuiApplication.primaryScreen()
    native = RegionSelector._logical_to_physical(point, screen.geometry(), None, screen.devicePixelRatio())
    return native.x(), native.y()


def overlaps_window(region: CaptureRegion, window: QWidget) -> bool:
    if not window.isVisible() or window.isMinimized():
        return False
    left, top, right, bottom = (native_rect(int(window.winId())) if native_desktop()
                                else widget_rect(window.frameGeometry(), window.devicePixelRatioF()))
    return (left < region.left + region.width and right > region.left
            and top < region.top + region.height and bottom > region.top)


def border_rects(region: CaptureRegion) -> tuple[tuple[int, int, int, int], ...]:
    x, y, w, h = region.left, region.top, region.width, region.height
    return (
        (x - BORDER, y - BORDER, w + 2 * BORDER, BORDER), (x - BORDER, y + h, w + 2 * BORDER, BORDER),
        (x - BORDER, y, BORDER, h), (x + w, y, BORDER, h),
    )


def handle_rect(region: CaptureRegion, bounds: tuple[int, int, int, int]):
    left, top, right, bottom = bounds
    x, y, w, h = region.left, region.top, region.width, region.height
    center = x + (w - HANDLE_WIDTH) // 2
    for handle_y in (y - HANDLE_HEIGHT, y + h):
        if top <= handle_y and handle_y + HANDLE_HEIGHT <= bottom:
            return center, handle_y, HANDLE_WIDTH, HANDLE_HEIGHT
    for handle_x in (x - HANDLE_WIDTH, x + w):
        if left <= handle_x and handle_x + HANDLE_WIDTH <= right:
            return handle_x, y + (h - HANDLE_HEIGHT) // 2, HANDLE_WIDTH, HANDLE_HEIGHT
    # A monitor can fit the capture but have only a narrow margin around it.
    margins = (y - top, bottom - y - h, x - left, right - x - w)
    if not any(margins):
        return None
    side = max(range(len(margins)), key=margins.__getitem__)
    size = margins[side]
    return ((center, top, HANDLE_WIDTH, size), (center, y + h, HANDLE_WIDTH, size),
            (left, y + (h - HANDLE_HEIGHT) // 2, size, HANDLE_HEIGHT),
            (x + w, y + (h - HANDLE_HEIGHT) // 2, size, HANDLE_HEIGHT))[side]


_OVERLAY_FLAGS = (Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                  | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus
                  | Qt.WindowType.NoDropShadowWindowHint)


class DragHandle(QLabel):
    pressed = Signal()
    dragged = Signal()

    def __init__(self) -> None:
        super().__init__("↔  영역 이동", None, _OVERLAY_FLAGS)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setStyleSheet("background-color: #b01921; color: white; font-weight: bold;")

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed.emit()
            event.accept()

    def mouseMoveEvent(self, event):  # noqa: N802
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.dragged.emit()
            event.accept()


class CaptureOutline:
    def __init__(self) -> None:
        self.strips = []
        self.native_windows = []
        self.handle = DragHandle()

    def place(self, region: CaptureRegion, *, edit_bounds=None) -> None:
        try:
            if not self.strips:
                for _ in border_rects(region):
                    strip = QWidget(None, _OVERLAY_FLAGS | Qt.WindowType.WindowTransparentForInput)
                    strip.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
                    strip.setStyleSheet("background-color: #ff0000")
                    self.strips.append(strip)
                if native_desktop():
                    self.native_windows = [int(strip.winId()) for strip in self.strips]
            for strip, rect in zip(self.strips, border_rects(region)):
                self._place_widget(strip, rect)
            rect = handle_rect(region, edit_bounds) if edit_bounds is not None else None
            if rect is None:
                self.handle.hide()
            else:
                self._place_widget(self.handle, rect)
        except Exception:
            self.hide()
            raise

    @staticmethod
    def _place_widget(widget, rect) -> None:
        x, y, width, height = rect
        if native_desktop():
            hwnd = int(widget.winId())
            if not widget.isVisible():
                widget.show()
            position = ctypes.windll.user32.SetWindowPos
            position.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT]
            if (not position(hwnd, ctypes.c_void_p(-1), x, y, width, height, 0x0010)
                    or native_rect(hwnd) != (x, y, x + width, y + height)):
                raise OSError("캡처 테두리 또는 이동 손잡이의 픽셀 위치를 확인하지 못했습니다.")
        else:
            screen = QGuiApplication.screenAt(QPoint(x, y)) or QGuiApplication.primaryScreen()
            ratio = screen.devicePixelRatio()
            widget.setGeometry(round(x / ratio), round(y / ratio), ceil(width / ratio), ceil(height / ratio))
            widget.show()

    def hide(self) -> None:
        self.handle.hide()
        for strip in self.strips:
            strip.close()
            strip.deleteLater()
        self.strips.clear()
        self.native_windows.clear()


def native_rect(hwnd: int) -> tuple[int, int, int, int]:
    bounds = wintypes.RECT()
    get_rect = ctypes.windll.user32.GetWindowRect
    get_rect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    if not get_rect(hwnd, ctypes.byref(bounds)):
        raise OSError("Windows 창의 실제 픽셀 위치를 확인하지 못했습니다.")
    return bounds.left, bounds.top, bounds.right, bounds.bottom


class FixedRegionCapture(MSSCapture):
    def __init__(self) -> None:
        self.region = None
        self.windows = ()

    def lock(self, region: CaptureRegion, outline: CaptureOutline) -> None:
        if (region.width, region.height) != (WIDTH, HEIGHT):
            raise ValueError(f"평가 캡처 크기는 {SIZE_LABEL} 실제 픽셀이어야 합니다.")
        self.windows = tuple(outline.native_windows)
        self.region = region

    def unlock(self) -> None:
        self.region, self.windows = None, ()

    def grab(self, region: CaptureRegion):
        if region != self.region:
            raise RuntimeError("세션이 시작되면 평가 캡처 영역을 변경할 수 없습니다.")
        if self.windows:
            expected = tuple((x, y, x + w, y + h) for x, y, w, h in border_rects(region))
            if tuple(native_rect(hwnd) for hwnd in self.windows) != expected:
                raise RuntimeError("화면 배율이나 배치가 변경되어 빨간 테두리를 확인할 수 없습니다.")
        return super().grab(region)
