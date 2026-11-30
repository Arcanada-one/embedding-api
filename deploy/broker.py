#!/usr/bin/python3 -I
"""Root-installed, embedding-api-only release transaction."""

import fcntl
import json
import math
import os
import pwd
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path("/opt/embedding-api")
RELEASES = ROOT / "releases"
CURRENT = ROOT / "current"
LOCK = Path("/run/embedding-api-release.lock")
TEMPLATE = Path("/usr/local/share/embedding-api/embedding-api.service")
UNIT = Path("/etc/systemd/system/embedding-api.service")
ORIGIN = "https://github.com/Arcanada-one/embedding-api.git"
HOST = "arcana-prd"
ADDRESS = "100.90.7.20"
PORT = 8300
MODEL = "BAAI/bge-m3"
DIMENSION = 1024
BUILDER = "embedding-api-build"
FILES = ("config.py", "main.py", "model.py", "revision.py", "requirements.txt")
ENV = {
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
    "LC_ALL": "C",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_NO_REPLACE_OBJECTS": "1",
}
SUPERSEDED = 76


class Refusal(RuntimeError):
    """Controlled failure safe to print to the workflow."""


def trusted(path: Path, *, directory: bool = False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        raise Refusal("Host path is not owned and protected by Root")


@contextmanager
def host_lock(path: Path = LOCK):
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise Refusal("Invalid release lock")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refusal("Embedding API release lock is held") from None
        yield
    finally:
        os.close(descriptor)


def command(*argv: str, timeout: int = 120, capture: bool = False) -> bytes:
    result = subprocess.run(
        argv,
        env=ENV,
        stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        timeout=timeout,
        check=True,
    )
    return result.stdout if capture else b""


def systemctl(*args: str, capture: bool = False):
    return command("/usr/bin/systemctl", *args, capture=capture)


def http_json(path: str, timeout: float, payload=None):
    argv = [
        "/usr/bin/curl",
        "--disable",
        "--fail",
        "--silent",
        "--noproxy",
        "*",
        "--max-time",
        str(timeout),
        "--max-filesize",
        "262144",
        "--write-out",
        "\n%{http_code}",
        f"http://{ADDRESS}:{PORT}{path}",
    ]
    data = None
    if payload is not None:
        argv.extend(["--header", "Content-Type: application/json", "--data-binary", "@-"])
        data = json.dumps(payload).encode()
    try:
        result = subprocess.run(
            argv,
            input=data,
            env=ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=timeout + 1,
        )
    except subprocess.SubprocessError:
        raise OSError("Service is not ready") from None
    body, _, status = result.stdout.rpartition(b"\n")
    if status != b"200":
        raise OSError("Service is not ready")
    if len(body) > 262144:
        raise Refusal("Oversized readiness response")
    return json.loads(body)


def validate_health(health, revision: str):
    if not isinstance(health, dict) or health.get("revision") != revision:
        raise Refusal("Health returned the wrong or missing release revision")
    if health.get("status") != "ok" or health.get("model") != MODEL or health.get("dimension") != DIMENSION:
        raise Refusal("Health did not confirm the expected ready embedding model")


def finite(value) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def canary_ok(body) -> bool:
    try:
        (item,) = body["data"]
        dense, sparse = item["dense"], item["sparse_weights"]
        return (
            body["model"] == MODEL
            and item["index"] == 0
            and isinstance(dense, list)
            and len(dense) == DIMENSION
            and all(map(finite, dense))
            and isinstance(sparse, dict)
            and bool(sparse)
            and all(isinstance(key, str) and finite(value) for key, value in sparse.items())
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def verify_service(revision: str):
    deadline = time.monotonic() + 180
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Refusal("Service readiness timed out")
        try:
            health = http_json("/health", min(5, remaining))
        except OSError:
            time.sleep(min(1, remaining))
            continue
        validate_health(health, revision)
        break
    payload = {"input": ["deployment readiness probe"]}
    if not canary_ok(http_json("/v1/embeddings/dense-sparse", 60, payload)):
        raise Refusal("Dense/sparse canary did not return the expected embedding")


def source_tip(repository: Path) -> str:
    if not repository.exists():
        command("/usr/bin/git", "init", "--bare", "--quiet", str(repository))
    command(
        "/usr/bin/git",
        "-C",
        str(repository),
        "-c",
        "http.followRedirects=false",
        "fetch",
        "--quiet",
        "--no-tags",
        "--no-recurse-submodules",
        "--depth=1",
        ORIGIN,
        "refs/heads/main",
    )
    tip = command("/usr/bin/git", "-C", str(repository), "rev-parse", "FETCH_HEAD^{commit}", capture=True)
    if not re.fullmatch(rb"[0-9a-f]{40}\n", tip):
        raise Refusal("Canonical main tip could not be identified")
    return tip[:-1].decode("ascii")


def freeze_venv(venv: Path):
    def walk_error(error):
        raise error

    for directory, dirs, files in os.walk(venv, topdown=True, onerror=walk_error, followlinks=False):
        root = Path(directory)
        os.chown(root, 0, 0)
        root.chmod(0o755)
        for name in dirs + files:
            path = root / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                if not path.resolve(strict=True).is_relative_to(venv):
                    raise Refusal("Virtual environment contains an escaping symlink")
                os.chown(path, 0, 0, follow_symlinks=False)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                os.chown(path, 0, 0)
                path.chmod(0o555 if info.st_mode & 0o111 else 0o444)
            elif not stat.S_ISDIR(info.st_mode):
                raise Refusal("Virtual environment contains an unsupported filesystem entry")


def build_venv(release: Path):
    venv = release / ".venv"
    builder = pwd.getpwnam(BUILDER)
    if builder.pw_uid == 0:
        raise Refusal("The release build account must be unprivileged")
    venv.mkdir(mode=0o700)
    os.chown(venv, builder.pw_uid, builder.pw_gid)
    command(
        "/usr/bin/systemd-run",
        "--wait",
        "--collect",
        "--quiet",
        "--unit=embedding-api-build",
        f"--property=User={BUILDER}",
        f"--property=Group={BUILDER}",
        "--property=NoNewPrivileges=yes",
        "--property=ProtectSystem=strict",
        "--property=ProtectHome=yes",
        "--property=PrivateTmp=yes",
        "--property=KillMode=control-group",
        "--property=RuntimeMaxSec=20min",
        "--property=UMask=0022",
        f"--property=ReadWritePaths={venv}",
        "/bin/sh",
        "-ec",
        '/usr/bin/python3.12 -m venv --copies "$1"; '
        '"$1/bin/python" -m pip --isolated install --no-cache-dir --requirement "$2"; '
        '"$1/bin/python" -m pip --isolated check',
        "embedding-install",
        str(venv),
        str(release / "requirements.txt"),
        timeout=1260,
    )
    freeze_venv(venv)


def prepare_release(repository: Path, revision: str) -> Path:
    release = RELEASES / revision
    if release.exists() or release.is_symlink():
        raise Refusal("Candidate release directory already exists; Root must inspect it before retrying")
    release.mkdir(mode=0o755)
    for name in FILES:
        entry = command("/usr/bin/git", "-C", str(repository), "ls-tree", revision, "--", name, capture=True)
        if not entry.startswith(b"100644 blob "):
            raise Refusal("Required source file is absent or is not a regular Git blob")
        content = command("/usr/bin/git", "-C", str(repository), "show", f"{revision}:{name}", capture=True)
        path = release / name
        path.write_bytes(content)
        path.chmod(0o444)
    build_venv(release)
    marker = release / "REVISION"
    marker.write_text(f"{revision}\n", encoding="ascii")
    marker.chmod(0o444)
    return release


def previous_release() -> tuple[Path, str, bytes, int]:
    if not CURRENT.is_symlink():
        raise Refusal("A previous managed release is required")
    previous = CURRENT.resolve(strict=True)
    if previous.parent != RELEASES or not re.fullmatch(r"[0-9a-f]{40}", previous.name):
        raise Refusal("Current release is outside the qualified release layout")
    trusted(previous, directory=True)
    trusted(previous / "REVISION")
    if (previous / "REVISION").read_bytes() != f"{previous.name}\n".encode():
        raise Refusal("Previous release marker does not match its directory")
    trusted(UNIT)
    if systemctl("show", "--property=FragmentPath", "--value", UNIT.name, capture=True).strip() != str(UNIT).encode():
        raise Refusal("Effective systemd unit does not match the installed fragment")
    if systemctl("show", "--property=DropInPaths", "--value", UNIT.name, capture=True).strip():
        raise Refusal("Systemd drop-ins require separate Root qualification")
    return previous, previous.name, UNIT.read_bytes(), stat.S_IMODE(UNIT.stat().st_mode)


def switch_release(release: Path, unit: bytes, mode: int):
    with tempfile.TemporaryDirectory(prefix=".link-", dir=ROOT) as staging:
        link = Path(staging) / "current"
        link.symlink_to(release)
        link.replace(CURRENT)
    with tempfile.NamedTemporaryFile(prefix=".embedding-api-", dir=UNIT.parent, delete=False) as staging_unit:
        staged = Path(staging_unit.name)
        try:
            staging_unit.write(unit)
            staging_unit.flush()
            os.fchmod(staging_unit.fileno(), mode)
            staged.replace(UNIT)
        finally:
            staged.unlink(missing_ok=True)
    systemctl("daemon-reload")


def restart_predecessor(revision: str):
    try:
        systemctl("start", UNIT.name)
        verify_service(revision)
    except Exception:
        raise Refusal("Cutover refused; previous release could not be verified. Root intervention required") from None


def restore_or_activate(
    candidate: Path,
    new_unit: bytes,
    previous: Path,
    old_revision: str,
    old_unit: bytes,
    old_mode: int,
    *,
    repository: Path,
    event: str,
) -> bool:
    try:
        systemctl("stop", UNIT.name)
        current = matches_tip(repository, event, candidate.name)
    except Exception:
        restart_predecessor(old_revision)
        raise
    if not current:
        restart_predecessor(old_revision)
        return False

    try:
        switch_release(candidate, new_unit, 0o644)
        systemctl("start", UNIT.name)
        verify_service(candidate.name)
    except Exception:
        try:
            systemctl("stop", UNIT.name)
            switch_release(previous, old_unit, old_mode)
            systemctl("start", UNIT.name)
            verify_service(old_revision)
        except Exception:
            raise Refusal("Activation failed; recovery could not be verified. Root intervention required") from None
        raise Refusal(f"Activation failed; rollback verified at {old_revision}") from None
    return True


def qualify_host():
    if os.geteuid() != 0 or socket.gethostname() != HOST:
        raise Refusal("Broker requires Root on arcana-prd")
    directories = {directory for path in (RELEASES, TEMPLATE, UNIT, LOCK) for directory in path.parents}
    directories.add(RELEASES)
    for directory in directories:
        trusted(directory, directory=True)
    trusted(TEMPLATE)
    interfaces = json.loads(command("/usr/sbin/ip", "-j", "-4", "addr", "show", "dev", "tailscale0", capture=True))
    if not any(info.get("local") == ADDRESS for interface in interfaces for info in interface.get("addr_info", [])):
        raise Refusal("The expected mesh address is absent from tailscale0")


def matches_tip(repository: Path, event: str, revision: str) -> bool:
    if source_tip(repository) == revision:
        return True
    if event == "push":
        return False
    raise Refusal("Manual revision ceased to be live main under the host lock")


def deploy(event: str, revision: str) -> int:
    qualify_host()
    with host_lock(), tempfile.TemporaryDirectory(prefix=".source-", dir=ROOT) as scratch:
        repository = Path(scratch) / "source.git"
        if not matches_tip(repository, event, revision):
            return SUPERSEDED
        previous, old_revision, old_unit, old_mode = previous_release()
        verify_service(old_revision)
        if old_revision == revision:
            print(f"Embedding API already serves verified revision {revision}")
            return 0
        candidate = prepare_release(repository, revision)
        recovery = candidate / "rollback"
        recovery.mkdir(mode=0o700)
        (recovery / UNIT.name).write_bytes(old_unit)
        (recovery / "previous.json").write_text(
            json.dumps({"revision": old_revision, "unit_mode": old_mode}) + "\n", encoding="ascii"
        )
        if not matches_tip(repository, event, revision):
            return SUPERSEDED
        if not restore_or_activate(
            candidate,
            TEMPLATE.read_bytes(),
            previous,
            old_revision,
            old_unit,
            old_mode,
            repository=repository,
            event=event,
        ):
            return SUPERSEDED
        print(f"Embedding API activation and canary verified at {revision}")
        return 0


def interrupted(_signal, _frame):
    raise Refusal("Release interrupted")


def main() -> int:
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, interrupted)
    try:
        if len(sys.argv) != 1:
            raise Refusal("Broker accepts no command-line arguments")
        line = sys.stdin.readline(64)
        wire = re.fullmatch(r"(push|workflow_dispatch) ([0-9a-f]{40})\n", line)
        if wire is None:
            raise Refusal("Broker needs the fixed event and full SHA on stdin")
        return deploy(*wire.groups())
    except Refusal as error:
        print(f"embedding-api-release: {error}", file=sys.stderr)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        print("embedding-api-release: host prerequisite or command failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
