"""Exact-tip gates for the embedding-api release workflow."""

import http.client
import json
import os
import re
import socket
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

MAIN = "refs/heads/main"
API_HOST = "api.github.com"
REF_PATH = "/repos/Arcanada-one/embedding-api/git/ref/heads/main"
BROKER = Path("/usr/local/sbin/embedding-api-release")
UNIT = Path("/usr/local/share/embedding-api/embedding-api.service")
RUNNER = "embedding-api-arcana-prd"
HOST = "arcana-prd"
SUPERSEDED = 76


def json_object(fields):
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def reject_json_constant(_value):
    raise ValueError("Nonstandard JSON constant")


def live_tip(token: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,500}", token):
        raise RuntimeError("GitHub read credential is missing or malformed")
    connection = http.client.HTTPSConnection(API_HOST, timeout=15)
    try:
        connection.request(
            "GET",
            REF_PATH,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "embedding-api-release",
            },
        )
        response = connection.getresponse()
        # http.client never follows a Location header.
        if response.status != 200:
            raise RuntimeError(f"GitHub main-tip request failed (HTTP {response.status})")
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError("Oversized response")
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=json_object, parse_constant=reject_json_constant)
        target = result["object"]
        if result["ref"] != MAIN or target["type"] != "commit" or not is_revision(target["sha"]):
            raise ValueError("Wrong ref or Git object")
        return target["sha"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        raise RuntimeError("GitHub main-tip response was unavailable or malformed") from None
    finally:
        connection.close()


def is_revision(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def fresh(event: str, revision: str, tip: str) -> bool:
    if not is_revision(tip):
        raise RuntimeError("Live main identity is missing or malformed")
    if revision == tip:
        return True
    if event == "push":
        print("::notice::Superseded main push skipped before activation.")
        return False
    raise RuntimeError("Stale manual release refused")


def check_installed(path: Path, digest: str):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError("Root qualification digest is absent")
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Qualified broker or unit template is absent")
    for directory in path.parents:
        info = directory.lstat()
        if directory.is_symlink() or info.st_uid != 0 or info.st_mode & 0o022:
            raise RuntimeError("Qualified broker and unit paths must be protected by Root")
    info = path.stat()
    if info.st_uid != 0 or info.st_mode & 0o022 or sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Qualified broker or unit template differs from the Root-approved bytes")


def qualify_runner():
    if os.environ.get("RELEASE_RUNNER") != RUNNER or socket.gethostname() != HOST:
        raise RuntimeError("Release refused on a non-qualified runner or host")
    check_installed(BROKER, os.environ.get("BROKER_SHA256", ""))
    check_installed(UNIT, os.environ.get("UNIT_SHA256", ""))
    subprocess.run(
        ["/usr/bin/sudo", "-n", "-l", str(BROKER)],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=10,
    )


def activate(event: str, revision: str):
    result = subprocess.run(
        ["/usr/bin/sudo", "-n", str(BROKER)],
        input=f"{event} {revision}\n",
        text=True,
        check=False,
    )
    if result.returncode == SUPERSEDED and event == "push":
        print("::notice::Superseded main push skipped under the host lock.")
    elif result.returncode:
        raise RuntimeError(f"Host broker refused or failed (exit {result.returncode})")


def run(stage: str, event: str, ref: str, ci_sha: str, revision: str, token: str):
    if stage not in {"early", "late"} or event not in {"push", "workflow_dispatch"} or ref != MAIN:
        raise RuntimeError("Release requires a main push or manual dispatch on main")
    if not is_revision(revision) or revision != ci_sha:
        raise RuntimeError("Release must select the exact full SHA tested by this CI run")
    if stage == "early" and not fresh(event, revision, live_tip(token)):
        return
    if (
        os.environ.get("RELEASE_ENABLED") != "1"
        or not re.fullmatch(r"[0-9a-f]{64}", os.environ.get("BROKER_SHA256", ""))
        or not re.fullmatch(r"[0-9a-f]{64}", os.environ.get("UNIT_SHA256", ""))
    ):
        raise RuntimeError("Release disabled. Root must qualify the broker, unit and dedicated runner")
    if stage == "early":
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="ascii") as output:
            output.write(f"revision={revision}\n")
        return
    qualify_runner()
    if fresh(event, revision, live_tip(token)):
        activate(event, revision)


if __name__ == "__main__":
    try:
        value = sys.stdin.readline(512)
        token = value.removesuffix("\n")
        run(*sys.argv[1:], token)
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        # Subprocess exception messages can contain argv. Emit only our own fixed diagnostics.
        message = str(error) if type(error) is RuntimeError else "Release prerequisite or command failed"
        print(f"::error::{message}", file=sys.stderr)
        sys.exit(1)
