"""``kcoral gpu-run``: AMDPilot's ``gpu-run`` usage and call states, served by KCoral."""

import fcntl
import json
import os
import sys
from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient
from support.runtime import fake_runtime_factory

from kcoral import Client
from kcoral import client as client_module
from kcoral.config import ServerConfig
from kcoral.errors import KCoralError, TransportError
from kcoral.server.app import create_app
from kcoral.tools import gpu_run, job_runner

ENVIRONMENT = (
    "KCORAL_URL",
    "KCORAL_CLIENT",
    "KCORAL_CLIENT_TOKEN",
    "KCORAL_GPU_RUN_ROOT",
    "KCORAL_GPU_RUN_EXCLUDE",
    "KCORAL_GPU_RUN_FALLBACK",
    "KCORAL_GPU_RUN_MAX_BYTES",
    "GPU_RUN_EXCLUSIVE_FROM",
    "GPU_RUN_QUEUE_TIMEOUT_S",
    "GPU_RUN_CALL_ID",
    "JOB_ID",
    "JOB_DEADLINE_TS",
)


@pytest.fixture
def job(monkeypatch, tmp_path):
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "job"
    (root / ".runs").mkdir(parents=True)
    (root / "src").mkdir()
    monkeypatch.chdir(root / "src")
    monkeypatch.setenv("KCORAL_URL", "http://testserver")
    return root


@pytest.fixture
def pool(monkeypatch, tmp_path):
    """A CPU server reached through ``Client``; yields each call's (client name, token)."""
    config = ServerConfig(
        device="cpu",
        sandbox="none",
        max_requests_per_worker=0,
        log_console=False,
        disk_cache_dir=tmp_path / "cache",
    )
    names = []
    with TestClient(create_app(config, runtime_factory=fake_runtime_factory)) as server:
        remote = Client("http://testserver")
        remote.close()
        remote._http = server

        def connect(url, *, client=None, token=None):
            names.append((client, token))
            return nullcontext(remote)

        monkeypatch.setattr(client_module, "Client", connect)
        yield names


def call_states(root):
    return [
        json.loads(path.read_text()) for path in sorted((root / ".runs/gpu.call").glob("*.json"))
    ]


def test_usage_matches_amdpilot(capsys):
    assert gpu_run.parse(["echo", "hi"]) == (1, None, ["echo", "hi"], False)
    assert gpu_run.parse(["--gpus", "2", "--timeout=30", "--", "x"]) == (2, 30, ["x"], False)
    assert gpu_run.parse(["--shared", "--exclusive", "x"]) == (1, None, ["x"], True)
    for argv in (
        [],
        ["--"],
        ["--gpus"],
        ["--gpus", "0", "x"],
        ["--timeout", "a", "x"],
        ["--exclusive=1", "x"],
    ):
        assert gpu_run.parse(argv) is None, argv
    assert gpu_run.main(["--gpus"]) == 2
    assert capsys.readouterr().err.startswith("usage: gpu-run")


def test_runs_in_a_copy_of_the_job_and_applies_its_files(job, pool, monkeypatch, capsys):
    (job / "src/kernel.py").write_text("old")
    (job / "src/stale.txt").write_text("stale")
    (job / ".git").mkdir()
    (job / ".git/objects").write_text("not sent")
    monkeypatch.setenv("JOB_ID", "job-7")
    monkeypatch.setenv("KCORAL_CLIENT_TOKEN", "pool-token")
    script = (
        "import os, pathlib, sys\n"
        "assert pathlib.Path.cwd().name == 'src'\n"
        "assert not os.path.exists('../.git') and not os.path.exists('../.runs')\n"
        "assert pathlib.Path('kernel.py').read_text() == 'old'\n"
        "pathlib.Path('kernel.py').write_text('new')\n"
        "pathlib.Path('out').mkdir()\n"
        "pathlib.Path('out/run.sh').write_text('#!/bin/sh\\n')\n"
        "pathlib.Path('out/run.sh').chmod(0o755)\n"
        "os.remove('stale.txt')\n"
        "print('remote ok'); print('remote err', file=sys.stderr); sys.exit(3)\n"
    )
    assert gpu_run.main([sys.executable, "-c", script]) == 3
    output = capsys.readouterr()
    assert output.out == "remote ok\n"
    assert output.err == "remote err\n"
    assert (job / "src/kernel.py").read_text() == "new"
    assert os.access(job / "src/out/run.sh", os.X_OK)
    assert not (job / "src/stale.txt").exists()
    assert (job / ".git/objects").read_text() == "not sent"
    assert pool == [("job-7", "pool-token")]
    [state] = call_states(job)
    assert state["state"] == "ended" and state["exit"] == 3
    assert state["requested_at"] <= state["granted_at"] <= state["finished_at"]
    assert state["wait_s"] >= 0 and state["run_s"] >= 0 and state["first_output_at"] is None
    assert state["kcoral"]["upload_bytes"] > 0 and state["kcoral"]["files_back"] == 2
    assert not (job / ".runs/gpu.call.lock").read_bytes()


def test_a_missing_command_is_the_commands_failure(job, pool, capsys):
    assert gpu_run.main(["no-such-command-for-gpu-run"]) == 127
    assert "was not found on the GPU server" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "code", "why"),
    [
        (KCoralError(503, "no node", kind="no_node"), 124, "queue deadline"),
        (KCoralError(503, "queue full", kind="router_busy"), 125, "refused"),
        (KCoralError(504, "timed out", kind="timeout"), 124, "time limit"),
        (KCoralError(502, "tunnel lost", kind="node_failed"), 1, "unknown"),
        (TransportError("connection refused"), 1, "cannot reach"),
    ],
)
def test_calls_that_did_not_finish_keep_amdpilots_exit_codes(job, monkeypatch, error, code, why):
    class Failing:
        def __init__(self, url, *, client=None, token=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, *args, **kwargs):
            raise error

    monkeypatch.setattr(client_module, "Client", Failing)
    assert gpu_run.main(["true"]) == code
    [state] = call_states(job)
    assert state["exit"] == code and state["granted_at"] is None and why in state["why"]


def test_exclusive_calls_go_to_amdpilots_gpu_run_or_are_refused(job, monkeypatch):
    assert gpu_run.main(["--exclusive", "true"]) == 125
    monkeypatch.setenv("GPU_RUN_EXCLUSIVE_FROM", "4")
    calls = []
    monkeypatch.setattr(gpu_run.os, "execv", lambda path, argv: calls.append((path, argv)))
    monkeypatch.setenv("KCORAL_GPU_RUN_FALLBACK", "/usr/local/bin/gpu-run")
    gpu_run.main(["--gpus", "4", "bench"])
    assert calls == [("/usr/local/bin/gpu-run", ["/usr/local/bin/gpu-run", "--gpus", "4", "bench"])]
    monkeypatch.setenv("GPU_RUN_EXCLUSIVE_FROM", "four")
    assert gpu_run.main(["bench"]) == 2
    assert call_states(job) == []


def test_one_call_per_job(job, monkeypatch):
    monkeypatch.setenv("GPU_RUN_QUEUE_TIMEOUT_S", "0.2")
    fd = os.open(job / ".runs/gpu.call.lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert gpu_run.main(["true"]) == 124
    finally:
        os.close(fd)
    [state] = call_states(job)
    assert "still holds its slot" in state["why"]


def test_files_over_the_limit_are_never_sent(job, monkeypatch):
    (job / "src/weights.bin").write_bytes(b"x" * 64)
    monkeypatch.setenv("KCORAL_GPU_RUN_MAX_BYTES", "16")
    assert gpu_run.main(["true"]) == 125
    assert "KCORAL_GPU_RUN_EXCLUDE" in call_states(job)[0]["why"]


def test_archive_keeps_links_inside_the_job(tmp_path):
    job = tmp_path / "job"
    (job / "src/nested").mkdir(parents=True)
    (job / "src/kernel.py").write_text("kernel")
    (job / "src/tool.sh").write_text("#!/bin/sh\n")
    (job / "src/tool.sh").chmod(0o755)
    (job / "src/nested/link").symlink_to("../kernel.py")
    (job / "skip").mkdir()
    (job / "skip/file").write_text("excluded")
    archive = gpu_run.pack(job, frozenset({"skip"}), 1024)
    copy = tmp_path / "copy"
    copy.mkdir()
    job_runner.unpack(archive, copy)
    assert (copy / "src/nested/link").read_text() == "kernel"
    assert (copy / "src/nested/link").is_symlink()
    assert os.access(copy / "src/tool.sh", os.X_OK)
    assert not (copy / "skip").exists()
    assert gpu_run.pack(job, frozenset({"skip"}), 1024) == archive  # unchanged: same bytes

    (job / "src/escape").symlink_to("/etc")
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="leaves the job directory"):
        job_runner.unpack(gpu_run.pack(job, frozenset(), 1024), outside)
    with pytest.raises(ValueError, match="KCORAL_GPU_RUN_EXCLUDE"):
        gpu_run.pack(job, frozenset(), 4)


def test_returned_files_are_never_written_through_links(tmp_path):
    root = tmp_path / "job"
    root.mkdir()
    (tmp_path / "elsewhere").mkdir()
    (root / "linked").symlink_to(tmp_path / "elsewhere")

    class File:
        def read_bytes(self):
            return b"data"

    outcome = {"changed": ["linked/out.txt"], "deleted": [], "executable": []}
    with pytest.raises(ValueError, match="symlink"):
        gpu_run.apply_files(root, outcome, {"linked/out.txt": File()})
    assert not (tmp_path / "elsewhere/out.txt").exists()
    with pytest.raises(ValueError):
        gpu_run.apply_files(root, {**outcome, "changed": ["../out.txt"]}, {"../out.txt": File()})
