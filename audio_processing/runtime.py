"""Make optional project-local NVIDIA runtime wheels visible on Windows."""

import os
from pathlib import Path
import sys
import sysconfig

_DIRECTORY_HANDLES = []
_ADDED = set()


def default_render_endpoint_id() -> str:
    """Query the current Windows endpoint outside PortAudio's device snapshot."""
    import ctypes as ct
    from uuid import UUID

    def guid(value):
        return (ct.c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le)

    def method(interface, slot, result, *args):
        table = ct.cast(interface, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
        return ct.WINFUNCTYPE(result, ct.c_void_p, *args)(table[slot])

    def check(result):
        if result < 0:
            raise OSError(f"Windows audio endpoint query failed (HRESULT 0x{result & 0xffffffff:08x})")

    ole = ct.WinDLL("ole32")
    init = ole.CoInitializeEx(None, 0)
    # RPC_E_CHANGED_MODE means this thread already has a different COM apartment.
    if init != -2147417850:
        check(init)
    enumerator, device, endpoint = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    try:
        clsid = guid("bcde0395-e52f-467c-8e3d-c4579291692e")
        iid = guid("a95664d2-9614-4f35-a746-de8db63617e6")
        check(ole.CoCreateInstance(ct.byref(clsid), None, 1, ct.byref(iid), ct.byref(enumerator)))
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint(eRender, eMultimedia).
        get_default = method(enumerator, 4, ct.c_long, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p))
        check(get_default(enumerator, 0, 1, ct.byref(device)))
        # IMMDevice::GetId returns a COM-allocated string.
        get_id = method(device, 5, ct.c_long, ct.POINTER(ct.c_void_p))
        check(get_id(device, ct.byref(endpoint)))
        return ct.wstring_at(endpoint)
    finally:
        if endpoint:
            ole.CoTaskMemFree(endpoint)
        for interface in (device, enumerator):
            if interface:
                method(interface, 2, ct.c_ulong)(interface)
        if init >= 0:
            ole.CoUninitialize()


# [내부 / 외부(os.add_dll_directory)] Windows의 NVIDIA 라이브러리 경로를 현재 프로세스에 등록한다.
def prepare_cuda_libraries(*, include_system=True):
    if sys.platform != "win32":
        return
    folders = []
    required = {"cublas64_12.dll", "cudnn64_9.dll"}
    found = set()
    paths = sys.path if include_system else {sysconfig.get_path(key) for key in ("purelib", "platlib")}
    for entry in paths:
        root = Path(entry) / "nvidia"
        if root.is_dir():
            for name in sorted(required):
                for library in root.glob(f"*/bin/{name}"):
                    folders.append(library.parent)
                    found.add(name)
            folders.extend(p.parent for p in root.glob("*/bin/nvrtc64*.dll"))
    if not include_system and required - found:
        missing = ", ".join(sorted(required - found))
        raise FileNotFoundError(f"프로젝트 NVIDIA 런타임 DLL 누락: {missing}")
    toolkit = os.environ.get("CUDA_PATH") if include_system else None
    if toolkit:
        folders.append(Path(toolkit)/"bin")
    for folder in dict.fromkeys(folders):
        path = str(folder.resolve())
        if path in _ADDED or not folder.is_dir():
            continue
        _DIRECTORY_HANDLES.append(os.add_dll_directory(path))
        os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
        _ADDED.add(path)
