"""Self-contained source uploaded to run one command in a copy of a job's directory.

``kcoral gpu-run`` sends the job's files and the command's working directory
relative to them. The files the command creates or changes come back in
``outputs/``, with the paths it deleted, for the caller to apply to its copy.
"""

from __future__ import annotations

import io
import os
import posixpath
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

#: The worker's GPU selection. Without a filesystem sandbox, a request that set
#: one of these could reach a card the server did not give it.
VISIBILITY_ENV = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def relative_path(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
        raise ValueError(f"expected a relative file path: {name!r}")
    return path


def unpack(archive, root):
    """Directories and regular files first, then symlinks that stay inside ``root``,
    so nothing is ever written through a link."""
    links = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for member in tar:
            path = relative_path(member.name)
            destination = root.joinpath(*path.parts)
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
                destination.chmod(0o700 if member.mode & 0o111 else 0o600)
            elif member.issym():
                resolved = posixpath.normpath(
                    posixpath.join(path.parent.as_posix(), member.linkname)
                )
                if (
                    posixpath.isabs(member.linkname)
                    or resolved == ".."
                    or resolved.startswith("../")
                ):
                    raise ValueError(f"input link leaves the job directory: {member.name!r}")
                links.append((path, member.linkname))
            else:
                raise ValueError(f"input is not a file, directory or link: {member.name!r}")
    for path, target in links:
        current = root
        for part in path.parts[:-1]:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"input link is inside another link: {path.as_posix()!r}")
            current.mkdir(exist_ok=True)
        os.symlink(target, current / path.name)


def manifest(root, exclude):
    """Regular files by relative path, with their size and modification time."""
    files = {}
    for directory, dirnames, filenames in os.walk(root):
        base = Path(directory)
        dirnames[:] = [
            name for name in dirnames if name not in exclude and not (base / name).is_symlink()
        ]
        for name in filenames:
            info = (base / name).lstat()
            if stat.S_ISREG(info.st_mode):
                files[(base / name).relative_to(root).as_posix()] = (info.st_size, info.st_mtime_ns)
    return files


def environment(overrides, root):
    env = {**os.environ, **overrides, "KCORAL_DIR": str(root)}
    for name in VISIBILITY_ENV:
        if name in os.environ:
            env[name] = os.environ[name]
        else:
            env.pop(name, None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def run(archive, argv, cwd, overrides, exclude):
    root = Path("job").absolute()
    reports = Path("outputs").absolute()
    root.mkdir()
    reports.mkdir()
    exclude = frozenset(exclude)
    unpack(archive, root)
    before = manifest(root, exclude)
    workdir = root.joinpath(*relative_path(cwd).parts) if cwd else root
    env = environment(overrides, root)
    target = argv[0]
    if "/" in target and not os.path.isabs(target):
        target = str(workdir / target)
    executable = shutil.which(target, path=env["PATH"])
    if executable is None or not workdir.is_dir():
        missing = argv[0] if executable is None else f"working directory {cwd!r}"
        print(f"gpu-run: {missing} was not found on the GPU server", file=sys.stderr)
        returncode = 127
    else:
        # Stay in the worker's process group so its timeout also kills subprocesses.
        returncode = subprocess.run(
            [executable, *argv[1:]], cwd=workdir, env=env, stdin=subprocess.DEVNULL
        ).returncode
    after = manifest(root, exclude)
    changed = sorted(name for name, signature in after.items() if before.get(name) != signature)
    executable_files = []
    for name in changed:
        source = root.joinpath(*PurePosixPath(name).parts)
        destination = reports.joinpath(*PurePosixPath(name).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if source.stat().st_mode & 0o111:
            executable_files.append(name)
    return {
        "returncode": returncode,
        "changed": changed,
        "deleted": sorted(set(before) - set(after)),
        "executable": executable_files,
    }
