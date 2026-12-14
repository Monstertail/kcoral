"""``kcoral gpu-run``: AMDPilot's ``gpu-run``, with KCoral workers running the calls.

``gpu-run [--gpus N] [--timeout SECONDS] [--shared] [--exclusive] [--] <command> [args...]``
keeps the usage, exit codes, one-call-per-job lock and call state files under
``.runs/gpu.call/`` of AMDPilot's ``gpu-run`` (``job-daemon/jobd/gpurun.py``), so
an agent, and what reads its calls, need not change. The call goes to the Router
or server at ``KCORAL_URL`` instead of the node's Fleet Daemon:

- The job's directory is uploaded; the command runs in a copy of it, from the
  same relative directory, and the files it creates, changes or deletes are
  applied back. Its output arrives when it ends. Excluded directories
  (``KCORAL_GPU_RUN_EXCLUDE``, comma-separated names) are neither sent nor
  returned.
- ``--exclusive``, or a width from ``GPU_RUN_EXCLUSIVE_FROM`` up, needs a node to
  itself, which this pool cannot grant: the call runs through the ``gpu-run``
  that ``KCORAL_GPU_RUN_FALLBACK`` names, and without one it is refused.
- The job's directory is ``KCORAL_GPU_RUN_ROOT``, else the nearest ancestor
  holding ``.runs/``, else the working directory.
- Requests are scheduled under ``KCORAL_CLIENT``, else ``JOB_ID``, else the host
  name, so a ``--lease-policy fair`` server takes turns between jobs, and carry
  ``KCORAL_CLIENT_TOKEN`` for a pool that requires a client token.

Exit codes: the command's; 124 when the queue deadline or its time limit passed;
125 when it never ran; 70 when it ran but its files did not come back; 1 when
the pool is unreachable; 2 for a usage error.
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import re
import secrets
import socket
import sys
import tarfile
import threading
import time
from pathlib import Path

USAGE = (
    "usage: gpu-run [--gpus N] [--timeout SECONDS] [--shared] [--exclusive] [--] "
    "<command> [args...]\n"
)
RUNS = ".runs"
LOCK = os.path.join(RUNS, "gpu.call.lock")
STATE_DIR = os.path.join(RUNS, "gpu.call")
DEADLINE = os.path.join(RUNS, "gpu.deadline")
DEADLINE_STATE = os.path.join(".jobd", "deadline.json")
WAIT_HEARTBEAT_S = 5.0
QUEUE_TIMEOUT = "GPU_RUN_QUEUE_TIMEOUT_S"
DEFAULT_QUEUE_TIMEOUT_S = 15 * 60
MAX_QUEUE_TIMEOUT_S = 4 * 3600
DEFAULT_TIMEOUT_S = 15 * 60
MAX_TIMEOUT_S = 4 * 3600
EXCLUSIVE_FROM = "GPU_RUN_EXCLUSIVE_FROM"
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_FILES_LOST = 70
EXIT_TIMEOUT = 124
EXIT_NOT_RUN = 125
DEFAULT_EXCLUDE = (RUNS, ".jobd", ".git", "__pycache__")
#: The Router's default request bound; a larger job directory is refused before upload.
DEFAULT_MAX_UPLOAD_BYTES = 256 * 1024**2
_SWITCHES = ("--shared", "--exclusive")
_CALL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.~-]{0,63}")


def parse(argv):
    """``(gpus, timeout, command, exclusive)``, or None for a usage error."""
    gpus, timeout, exclusive = 1, None, False
    while argv and argv[0].split("=", 1)[0] in ("--gpus", "--timeout", *_SWITCHES):
        if argv[0] in _SWITCHES:
            exclusive = exclusive or argv[0] == "--exclusive"
            argv = argv[1:]
            continue
        flag, sep, value = argv[0].partition("=")
        if flag in _SWITCHES:
            return None
        if sep:
            argv = argv[1:]
        elif len(argv) > 1:
            value, argv = argv[1], argv[2:]
        else:
            return None
        if not value.isdecimal() or int(value) < 1:
            return None
        if flag == "--gpus":
            gpus = int(value)
        else:
            timeout = int(value)
    if argv and argv[0] == "--":
        argv = argv[1:]
    return (gpus, timeout, argv, exclusive) if argv else None


def exclusive_from(environ):
    """The width from which every call is exclusive, or None; ValueError for a bad value."""
    raw = environ.get(EXCLUSIVE_FROM, "").strip()
    if not raw:
        return None
    if not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"{EXCLUSIVE_FROM} must be a card count, not {raw!r}")
    return int(raw)


def job_root(start, environ):
    configured = environ.get("KCORAL_GPU_RUN_ROOT")
    if configured:
        return Path(configured).absolute()
    path = Path(start).absolute()
    for candidate in (path, *path.parents):
        if (candidate / RUNS).is_dir():
            return candidate
    return path


def exclusions(environ):
    raw = environ.get("KCORAL_GPU_RUN_EXCLUDE")
    names = DEFAULT_EXCLUDE if raw is None else (RUNS, *raw.split(","))
    return tuple(sorted({name.strip() for name in names if name.strip()}))


def _number(raw):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _epoch(path):
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
        value = float(json.loads(raw).get("deadline_ts")) if raw.startswith("{") else float(raw)
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return value if value > 0 else None


def queue_budget(root, environ):
    """Seconds this call may wait, bounded by the job's remaining time."""
    explicit = _number(environ.get(QUEUE_TIMEOUT))
    if explicit is not None:
        return min(explicit, MAX_QUEUE_TIMEOUT_S)
    deadline = _epoch(root / DEADLINE_STATE) or _epoch(root / DEADLINE)
    if deadline is None:
        deadline = _number(environ.get("JOB_DEADLINE_TS"))
    if deadline is None:
        return DEFAULT_QUEUE_TIMEOUT_S
    return max(0.0, min(deadline - time.time(), MAX_QUEUE_TIMEOUT_S))


def write_state(root, call_id, **fields):
    path = root / STATE_DIR / f"{call_id}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({"call_id": call_id, **fields}, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except OSError:
        pass


def end_state(root, call_id, code, requested_at, timing=None, why=None, kcoral=None):
    """The one terminal state every exit path writes, in AMDPilot's schema."""
    timing = timing or {}
    granted_at = timing.get("granted_at")
    finished_at = timing.get("finished_at") or time.time()
    fields = {
        "state": "ended",
        "pid": os.getpid(),
        "exit": code,
        "requested_at": requested_at,
        "granted_at": granted_at,
        "first_output_at": None,
        "finished_at": finished_at,
        "wait_s": None if granted_at is None else max(0.0, granted_at - requested_at),
        "run_s": max(0.0, finished_at - (granted_at or requested_at)),
    }
    if why is not None:
        fields["why"] = why
    if kcoral is not None:
        fields["kcoral"] = kcoral
    write_state(root, call_id, **fields)


def acquire_lock(root, seconds):
    """The job's one call slot, or None after ``seconds``; a waiting caller holds no GPU."""
    path = root / LOCK
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    except OSError as exc:
        sys.stderr.write(f"gpu-run: cannot open this job's call lock {path}: {exc}\n")
        return None
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                return None
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        except OSError as exc:
            os.close(fd)
            sys.stderr.write(f"gpu-run: cannot take this job's call lock {path}: {exc}\n")
            return None


def pack(root, exclude, limit):
    """The job's files as a reproducible archive, so an unchanged tree is not sent again."""
    buffer, total = io.BytesIO(), 0
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:

        def add(info, path=None):
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if path is None:
                tar.addfile(info)
            else:
                with path.open("rb") as stream:
                    tar.addfile(info, stream)

        for directory, dirnames, filenames in os.walk(root):
            base = Path(directory)
            entries = sorted(name for name in dirnames if name not in exclude)
            dirnames[:] = [name for name in entries if not (base / name).is_symlink()]
            for name in sorted([*entries, *filenames]):
                path = base / name
                relative = path.relative_to(root).as_posix()
                info = tarfile.TarInfo(relative)
                status = path.lstat()
                info.mtime = int(status.st_mtime)
                if path.is_symlink():
                    info.type, info.linkname = tarfile.SYMTYPE, os.readlink(path)
                    add(info)
                elif name in entries:
                    info.type, info.mode = tarfile.DIRTYPE, 0o755
                    add(info)
                elif path.is_file():
                    total += status.st_size
                    if total > limit:
                        size = f"{limit / 1024**2:.0f} MiB" if limit >= 1024**2 else f"{limit} B"
                        raise ValueError(
                            f"the job's files exceed {size}; exclude large directories with "
                            "KCORAL_GPU_RUN_EXCLUDE"
                        )
                    info.size = status.st_size
                    info.mode = 0o755 if status.st_mode & 0o111 else 0o644
                    add(info, path)
    return buffer.getvalue()


def build_program(archive, command, cwd, exclude):
    from kcoral.client import Program

    program = Program()
    module = program.upload(
        id="job_runner",
        kind="module",
        source=Path(__file__).with_name("job_runner.py").read_text(),
    )
    runner = program.get_function(id="runner", module=module, name="run")
    inputs = program.upload(id="inputs", kind="bytes", value=archive)
    outcome = program.run(id="run", fn=runner, args=[inputs, command, cwd, {}, list(exclude)])
    program.return_(key="outcome", value=outcome)
    program.return_folder(key="files", path="outputs")
    return program


def _target(root, name):
    """Where a returned path lands, refusing a path through or onto a symlink."""
    from kcoral.tools.runner import relative_path

    parts = relative_path(name).parts
    current = root
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name}: its directory is a symlink in the job")
        current.mkdir(exist_ok=True)
    target = current / parts[-1]
    if target.is_symlink():
        raise ValueError(f"{name}: a symlink in the job")
    return target


def apply_files(root, outcome, files):
    """Write what the command created or changed and remove what it deleted."""
    executable = set(outcome["executable"])
    for name in outcome["changed"]:
        target = _target(root, name)
        existed = target.exists()
        temporary = target.with_name(f".{target.name}.gpu-run-{secrets.token_hex(4)}")
        temporary.write_bytes(files[name].read_bytes())
        mode = target.stat().st_mode & 0o7777 if existed else 0o644
        os.chmod(temporary, mode | 0o111 if name in executable else mode & ~0o111)
        os.replace(temporary, target)
    for name in outcome["deleted"]:
        target = _target(root, name)
        if target.is_file():
            target.unlink()


def client_name(environ):
    return environ.get("KCORAL_CLIENT") or environ.get("JOB_ID") or socket.gethostname()


def fallback(argv, environ):
    target = environ.get("KCORAL_GPU_RUN_FALLBACK")
    if not target:
        sys.stderr.write(
            "[gpu-run] an exclusive call needs a node to itself, which the KCoral pool cannot "
            "grant; set KCORAL_GPU_RUN_FALLBACK to AMDPilot's gpu-run\n"
        )
        return EXIT_NOT_RUN
    os.execv(target, [target, *argv])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parsed = parse(argv)
    if parsed is None:
        sys.stderr.write(USAGE)
        return EXIT_USAGE
    gpus, timeout, command, flagged = parsed
    environ = os.environ
    try:
        floor = exclusive_from(environ)
    except ValueError as exc:
        sys.stderr.write(f"gpu-run: {exc}\n")
        return EXIT_USAGE
    if flagged or (floor is not None and gpus >= floor):
        return fallback(argv, environ)
    url = environ.get("KCORAL_URL")
    if not url:
        sys.stderr.write("gpu-run: set KCORAL_URL to the KCoral Router\n")
        return EXIT_FAILED
    if gpus > 8:
        sys.stderr.write("[gpu-run] a call can use at most 8 GPUs\n")
        return EXIT_NOT_RUN
    root = job_root(os.getcwd(), environ)
    cwd = Path(os.getcwd()).absolute()
    relative = cwd.relative_to(root).as_posix() if cwd.is_relative_to(root) else ""
    budget = queue_budget(root, environ)
    call_id = environ.get("GPU_RUN_CALL_ID") or ""
    if not _CALL_ID.fullmatch(call_id):
        call_id = "g-" + secrets.token_hex(6)
    requested_at = time.time()
    waiting = {
        "state": "waiting",
        "pid": os.getpid(),
        "since": requested_at,
        "requested_at": requested_at,
        "queue_timeout_s": budget,
    }
    write_state(root, call_id, **waiting, heartbeat_at=requested_at)
    waiting_done = threading.Event()

    def heartbeat():
        while not waiting_done.wait(WAIT_HEARTBEAT_S):
            write_state(root, call_id, **waiting, heartbeat_at=time.time())

    beat = threading.Thread(target=heartbeat, name="gpu-run-wait", daemon=True)
    beat.start()

    def finish(code, why=None, timing=None, kcoral=None):
        waiting_done.set()
        beat.join(timeout=WAIT_HEARTBEAT_S * 2)
        end_state(root, call_id, code, requested_at, timing=timing, why=why, kcoral=kcoral)
        if why is not None:
            sys.stderr.write(f"[gpu-run] {why}\n")
        return code

    lock = acquire_lock(root, budget)
    if lock is None:
        return finish(
            EXIT_TIMEOUT,
            f"another GPU call of this job still holds its slot "
            f"after {budget:.0f}s (queue deadline)",
        )
    try:
        return _call(root, relative, command, gpus, timeout, environ, finish)
    finally:
        os.close(lock)


def _call(root, cwd, command, gpus, timeout, environ, finish):
    from kcoral.client import Client
    from kcoral.errors import KCoralError, ProtocolError, TransportError

    exclude = exclusions(environ)
    try:
        limit = int(environ.get("KCORAL_GPU_RUN_MAX_BYTES") or DEFAULT_MAX_UPLOAD_BYTES)
        archive = pack(root, frozenset(exclude), limit)
    except (OSError, ValueError) as exc:
        return finish(EXIT_NOT_RUN, f"cannot send the job's files: {exc}")
    program = build_program(archive, command, cwd, exclude)
    try:
        with Client(
            environ["KCORAL_URL"],
            client=client_name(environ),
            token=environ.get("KCORAL_CLIENT_TOKEN") or None,
        ) as client:
            result = client.execute(
                program,
                timeout_seconds=min(timeout or DEFAULT_TIMEOUT_S, MAX_TIMEOUT_S),
                gpu_count=gpus if gpus > 1 else None,
            )
    except KCoralError as exc:
        if exc.status_code == 504:
            return finish(EXIT_TIMEOUT, "the command's time limit expired")
        if exc.status_code == 503 and exc.kind == "no_node":
            return finish(
                EXIT_TIMEOUT, f"no GPU became free before the pool's queue deadline: {exc.message}"
            )
        if exc.status_code in (400, 413, 503):
            return finish(EXIT_NOT_RUN, f"the pool refused the call: {exc}")
        return finish(EXIT_FAILED, f"the call's outcome is unknown: {exc}")
    except (TransportError, ProtocolError) as exc:
        return finish(EXIT_FAILED, f"cannot reach the KCoral pool: {exc}")
    finished_at = time.time()
    timing = {
        "finished_at": finished_at,
        "granted_at": finished_at - (result.elapsed_ms - result.lease_wait_ms) / 1000,
    }
    kcoral = {
        "queue_ms": result.queue_ms,
        "elapsed_ms": result.elapsed_ms,
        "lease_wait_ms": result.lease_wait_ms,
        "lease_held_ms": result.lease_held_ms,
        "upload_bytes": len(archive),
    }
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.stdout_truncated or result.stderr_truncated:
        sys.stderr.write("[gpu-run] the command's output was truncated\n")
    if not result.completed:
        error = result.error or {}
        return finish(
            EXIT_NOT_RUN,
            f"the pool could not run the command: {error.get('message', error)}",
            timing,
            kcoral,
        )
    outcome = result["outcome"]
    code = outcome["returncode"]
    code = code if code >= 0 else 128 - code
    try:
        apply_files(root, outcome, result["files"].files)
    except (OSError, ValueError, KeyError) as exc:
        return finish(
            EXIT_FILES_LOST,
            f"the command ran but its files did not come back: {exc}",
            timing,
            kcoral,
        )
    kcoral["files_back"] = len(outcome["changed"])
    return finish(code, timing=timing, kcoral=kcoral)
