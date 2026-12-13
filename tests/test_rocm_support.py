"""AMD ROCm device selection, without an AMD GPU."""

import os
import shutil
from pathlib import Path

import pytest
from support.runtime import fake_runtime_factory

from kcoral.runtime.worker import worker_main
from kcoral.support import rocm
from kcoral.support import sandbox as sandboxing
from kcoral.support.rocm import GPUNode, _HIPErrorAPI
from kcoral.support.sandbox import Sandbox
from kcoral.tools.runner import environment


def _topology(root: Path, nodes: dict[str, dict[str, int]]) -> Path:
    for name, properties in nodes.items():
        (root / name).mkdir(parents=True)
        lines = [f"{key} {value}" for key, value in properties.items()]
        (root / name / "properties").write_text("\n".join(lines) + "\n")
    return root


def test_gpu_ids_count_only_the_cards_this_process_can_open_in_node_order(tmp_path):
    topology = _topology(
        tmp_path / "nodes",
        {
            "0": {"simd_count": 0, "cpu_cores_count": 96},  # the CPU
            "10": {"simd_count": 1024, "drm_render_minor": 152, "unique_id": 7},
            "2": {"simd_count": 1024, "drm_render_minor": 128, "unique_id": 5},
            "3": {"simd_count": 1024, "drm_render_minor": 136, "unique_id": 6},
        },
    )
    dri = tmp_path / "dri"
    dri.mkdir()
    for minor in (128, 152):  # renderD136 belongs to another container
        (dri / f"renderD{minor}").touch()

    assert rocm.gpu_nodes(topology, dri) == [GPUNode(2, 128, 5), GPUNode(10, 152, 7)]


def test_missing_topology_means_no_amd_gpu(tmp_path):
    assert rocm.gpu_nodes(tmp_path / "absent", tmp_path) == []


def test_render_minor_and_utilization_follow_the_gpu_id(monkeypatch, tmp_path):
    monkeypatch.setattr(rocm, "gpu_nodes", lambda: [GPUNode(2, 128, None), GPUNode(3, 136, None)])
    busy = tmp_path / "renderD136" / "device"
    busy.mkdir(parents=True)
    (busy / "gpu_busy_percent").write_text("42\n")

    assert rocm.render_minor(1) == 136
    assert rocm.render_minor(2) is None
    assert rocm.kernel_utilization(1, drm=tmp_path) == 42
    # Unreadable means possibly busy, never idle.
    assert rocm.kernel_utilization(0, drm=tmp_path) is None


@pytest.mark.parametrize("vendor, expected", [("amd", True), ("nvidia", False)])
def test_vendor_override(monkeypatch, vendor, expected):
    monkeypatch.setenv("KCORAL_GPU_VENDOR", vendor)
    rocm.available.cache_clear()
    try:
        assert rocm.available() is expected
    finally:
        rocm.available.cache_clear()


class _Function:
    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class _Library:
    def __init__(self, errors):
        self.hipGetLastError = _Function(lambda: errors.pop(0))
        self.hipGetErrorName = _Function(lambda code: b"hipErrorInvalidValue")
        self.hipGetErrorString = _Function(lambda code: b"invalid argument")


def test_hip_error_api_consumes_and_formats_last_error():
    api = _HIPErrorAPI(_Library([1, 0]))

    assert api.take_last_error() == "HIP error hipErrorInvalidValue (1): invalid argument"
    assert api.take_last_error() is None


def test_amd_sandbox_mounts_kfd_and_only_the_assigned_render_nodes(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bwrap")
    monkeypatch.setattr(sandboxing.rocm, "available", lambda: True)
    monkeypatch.setattr(sandboxing.rocm, "render_minor", {0: 136, 2: 152}.__getitem__)
    nodes = {"/dev/kfd", *(f"/dev/dri/renderD{128 + 8 * i}" for i in range(8))}
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: str(path) in nodes or original_exists(path))
    instance = Sandbox()
    try:
        command = instance.command((0, 2))
        devices = {command[i + 1] for i, arg in enumerate(command) if arg == "--dev-bind"}
        assert nodes & devices == {"/dev/kfd", "/dev/dri/renderD136", "/dev/dri/renderD152"}
        assert not any(device.startswith("/dev/nvidia") for device in devices)
    finally:
        instance.close()


def test_a_tool_request_cannot_change_the_workers_gpu_selection(monkeypatch, tmp_path):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3")
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    env = environment(
        {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "1", "EXPERIMENT": "a"}, tmp_path
    )

    assert env["HIP_VISIBLE_DEVICES"] == "3"
    assert "ROCR_VISIBLE_DEVICES" not in env
    assert env["EXPERIMENT"] == "a"


def test_amd_worker_selects_its_card_with_the_hip_mask(monkeypatch):
    class Connection:
        incoming = iter([{"__startup__": "initialize"}, None])

        def send(self, message):
            pass

        def recv(self):
            return next(self.incoming)

    monkeypatch.setattr("kcoral.runtime.worker.rocm.available", lambda: True)
    monkeypatch.setattr("kcoral.runtime.worker.os.setsid", lambda: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "before-test")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    worker_main("1", Connection(), fake_runtime_factory, max_requests=0)

    # HIP would apply either inherited mask over the card the parent picked.
    assert os.environ["HIP_VISIBLE_DEVICES"] == "1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert "ROCR_VISIBLE_DEVICES" not in os.environ
