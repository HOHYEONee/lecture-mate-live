"""Fixed physical-pixel capture and an exterior, click-through red outline."""

import ctypes
from ctypes import wintypes
from math import ceil
import os

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget

from desktop_app.region_selector import RegionSelector
from frame_processing.capture import MSSCapture
from interface_spec.contracts import CaptureRegion

WIDTH, HEIGHT, BORDER = 1280, 720, 3


def fixed_region(x: int, y: int, bounds: tuple[int, int, int, int]) -> CaptureRegion:
    left, top, right, bottom = bounds
    if right - left < WIDTH or bottom - top < HEIGHT:
        raise ValueError("1280×720 실제 픽셀 영역을 배치할 수 있는 모니터가 필요합니다.")
    return CaptureRegion(max(left, min(x - WIDTH // 2, right - WIDTH)),
                         max(top, min(y - HEIGHT // 2, bottom - HEIGHT)), WIDTH, HEIGHT)


def border_rects(region: CaptureRegion) -> tuple[tuple[int, int, int, int], ...]:
    x, y, w, h = region.left, region.top, region.width, region.height
    return (
        (x - BORDER, y - BORDER, w + 2 * BORDER, BORDER), (x - BORDER, y + h, w + 2 * BORDER, BORDER),
        (x - BORDER, y, BORDER, h), (x + w, y, BORDER, h),
    )


class RegionPicker(RegionSelector):
    """On Windows, take the click position directly in native screen pixels."""

    def mouseReleaseEvent(self, event):  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        try:
            if os.name == "nt":
                x, y = physical_cursor_position()
                result = region_on_monitor(x, y, self._physical_monitor_rects.values())
            else:
                point = event.globalPosition().toPoint()
                screen = QGuiApplication.screenAt(point)
                if screen is None:
                    return
                geometry = screen.geometry()
                ratio = screen.devicePixelRatio()
                bounds = (round(geometry.left() * ratio), round(geometry.top() * ratio),
                          round((geometry.left() + geometry.width()) * ratio),
                          round((geometry.top() + geometry.height()) * ratio))
                center = self._logical_to_physical(point, geometry, bounds, ratio)
                result = fixed_region(center.x(), center.y(), bounds)
        except (OSError, ValueError) as exc:
            result = str(exc)
        self._selection_completed = True
        self.close()
        self.region_selected.emit(result)


def physical_cursor_position() -> tuple[int, int]:
    point = wintypes.POINT()
    get_cursor = ctypes.windll.user32.GetPhysicalCursorPos
    get_cursor.argtypes = [ctypes.POINTER(wintypes.POINT)]
    if not get_cursor(ctypes.byref(point)):
        raise OSError("Windows 마우스의 실제 픽셀 좌표를 확인할 수 없습니다.")
    return point.x, point.y


def region_on_monitor(x: int, y: int, monitors) -> CaptureRegion:
    for bounds in monitors:
        left, top, right, bottom = bounds
        if left <= x < right and top <= y < bottom:
            return fixed_region(x, y, bounds)
    raise ValueError("Windows 모니터의 실제 픽셀 좌표를 확인할 수 없습니다.")


class CaptureOutline:
    def __init__(self) -> None:
        self.strips = []
        self.native_windows = []

    def place(self, region: CaptureRegion) -> None:
        self.hide()
        try:
            for x, y, width, height in border_rects(region):
                strip = QWidget(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                                | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowTransparentForInput
                                | Qt.WindowType.WindowDoesNotAcceptFocus)
                strip.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
                strip.setStyleSheet("background-color: #ff0000")
                self.strips.append(strip)
                if os.name == "nt":
                    hwnd = int(strip.winId())
                    strip.show()
                    self._native_place(hwnd, x, y, width, height)
                    self.native_windows.append(hwnd)
                else:
                    screen = QGuiApplication.screenAt(QPoint(x, y)) or QGuiApplication.primaryScreen()
                    ratio = screen.devicePixelRatio()
                    strip.setGeometry(QRect(round(x / ratio), round(y / ratio), ceil(width / ratio), ceil(height / ratio)))
                    strip.show()
        except Exception:
            self.hide()
            raise

    @staticmethod
    def _native_place(hwnd: int, x: int, y: int, width: int, height: int) -> None:
        user32 = ctypes.windll.user32
        position = user32.SetWindowPos
        position.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, wintypes.UINT]
        if (not position(hwnd, ctypes.c_void_p(-1), x, y, width, height, 0x0010)
                or native_rect(hwnd) != (x, y, x + width, y + height)):
            raise OSError("빨간 테두리의 실제 픽셀 위치를 확인하지 못했습니다.")

    def hide(self) -> None:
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
        raise OSError("빨간 테두리 창의 위치를 확인하지 못했습니다.")
    return bounds.left, bounds.top, bounds.right, bounds.bottom


class FixedRegionCapture(MSSCapture):
    def __init__(self, region: CaptureRegion, outline: CaptureOutline) -> None:
        if (region.width, region.height) != (WIDTH, HEIGHT):
            raise ValueError("평가 캡처 크기는 1280×720 실제 픽셀이어야 합니다.")
        self.region = region
        self.windows = tuple(outline.native_windows)

    def grab(self, region: CaptureRegion):
        if region != self.region:
            raise RuntimeError("세션이 시작되면 평가 캡처 영역을 변경할 수 없습니다.")
        if os.name == "nt":
            expected = tuple((x, y, x + w, y + h) for x, y, w, h in border_rects(region))
            actual = tuple(native_rect(hwnd) for hwnd in self.windows)
            if actual != expected:
                raise RuntimeError("화면 배율이나 배치가 변경되어 빨간 테두리를 확인할 수 없습니다.")
        return super().grab(region)
