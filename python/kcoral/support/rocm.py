"""AMD ROCm device identity, utilization and HIP runtime error APIs.

A GPU id on a ROCm server is the index HIP gives a card when no visibility mask
is set: the GPU nodes of the KFD topology, in node order, that this process can
open. In a container that is the set of render nodes it was given.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
DRI = Path("/dev/dri")
DRM_SYSFS = Path("/sys/class/drm")
KFD = Path("/dev/kfd")
#: Masks that renumber HIP devices. A worker replaces them with its own.
VISIBILITY_ENV = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


@dataclass(frozen=True)
class GPUNode:
    node: int
    render_minor: int
    unique_id: int | None


def _properties(path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(" ")
        try:
            values[key] = int(value)
        except ValueError:
            continue
    return values


def gpu_nodes(topology: Path = TOPOLOGY, dri: Path = DRI) -> list[GPUNode]:
    """This process's GPUs in HIP order; empty where there is no KFD topology."""
    if not topology.is_dir():
        return []
    entries = [entry for entry in topology.iterdir() if entry.name.isdigit()]
    nodes = []
    for entry in sorted(entries, key=lambda entry: int(entry.name)):
        try:
            properties = _properties(entry / "properties")
        except OSError:
            continue
        minor = properties.get("drm_render_minor")
        if properties.get("simd_count", 0) <= 0 or minor is None:
            continue  # a CPU node
        if not os.access(dri / f"renderD{minor}", os.R_OK | os.W_OK):
            continue  # a card this process was not given
        nodes.append(GPUNode(int(entry.name), minor, properties.get("unique_id")))
    return nodes


@cache
def available() -> bool:
    """Whether GPU ids name AMD cards. ``KCORAL_GPU_VENDOR=amd|nvidia`` decides
    explicitly; otherwise a readable ``/dev/kfd`` with at least one GPU does."""
    vendor = os.environ.get("KCORAL_GPU_VENDOR", "").strip().lower()
    if vendor in ("amd", "rocm", "hip"):
        return True
    if vendor in ("nvidia", "cuda"):
        return False
    return os.access(KFD, os.R_OK | os.W_OK) and bool(gpu_nodes())


def _node(gpu_id: int) -> GPUNode | None:
    nodes = gpu_nodes()
    return nodes[gpu_id] if 0 <= gpu_id < len(nodes) else None


def render_minor(gpu_id: int) -> int | None:
    """The ``/dev/dri/renderD<minor>`` number of a GPU id."""
    node = _node(gpu_id)
    return None if node is None else node.render_minor


def kernel_utilization(gpu_id: int, drm: Path = DRM_SYSFS) -> int | None:
    """The driver's ``gpu_busy_percent``; None if it cannot tell, which callers
    must treat as possibly busy."""
    node = _node(gpu_id)
    if node is None:
        return None
    busy = drm / f"renderD{node.render_minor}" / "device" / "gpu_busy_percent"
    try:
        return int(busy.read_text())
    except (OSError, ValueError):
        return None


class _HIPErrorAPI:
    """The small HIP runtime surface needed to inspect its last-error slot."""

    def __init__(self, library: Any) -> None:
        self._get_last_error = library.hipGetLastError
        self._get_last_error.argtypes = []
        self._get_last_error.restype = ctypes.c_int
        self._get_error_name = library.hipGetErrorName
        self._get_error_name.argtypes = [ctypes.c_int]
        self._get_error_name.restype = ctypes.c_char_p
        self._get_error_string = library.hipGetErrorString
        self._get_error_string.argtypes = [ctypes.c_int]
        self._get_error_string.restype = ctypes.c_char_p

    def take_last_error(self) -> str | None:
        code = self._get_last_error()
        if code == 0:
            return None
        name = _decode(self._get_error_name(code), "hipErrorUnknown")
        description = _decode(self._get_error_string(code), "unknown error")
        return f"HIP error {name} ({code}): {description}"


def _decode(value: bytes | None, fallback: str) -> str:
    return value.decode("utf-8", errors="replace") if value is not None else fallback


@cache
def hip_error_api() -> _HIPErrorAPI:
    """The HIP runtime torch already loaded: the last-error slot is per runtime,
    so loading a second copy would read an empty one."""
    candidates = ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"]
    try:
        import torch

        candidates.insert(0, str(Path(torch.__file__).parent / "lib" / "libamdhip64.so"))
    except Exception:
        pass
    failures: list[str] = []
    for mode in (getattr(os, "RTLD_NOLOAD", 0) | ctypes.RTLD_GLOBAL, ctypes.RTLD_GLOBAL):
        for candidate in dict.fromkeys(candidates):
            try:
                return _HIPErrorAPI(ctypes.CDLL(candidate, mode=mode))
            except (AttributeError, OSError) as exc:
                failures.append(f"{candidate}: {exc}")
    raise RuntimeError("could not load libamdhip64 to inspect HIP errors: " + "; ".join(failures))
