"""Root-only preparation of the service's cache directories."""

import grp
import os
import stat
import sys
from pathlib import Path

from deploy.broker import Refusal, trusted

CACHE = Path("/var/cache/embedding-api")


def prepare_directory(path: Path, owner: int, group: int):
    try:
        path.mkdir(mode=0o750)
    except FileExistsError:
        # Existing paths must be qualified as they are. Never repair them here.
        pass
    else:
        os.chown(path, owner, group, follow_symlinks=False)
        path.chmod(0o750)

    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != owner
        or info.st_gid != group
        or stat.S_IMODE(info.st_mode) != 0o750
    ):
        raise Refusal(f"Cache directory requires Root qualification: {path}")


def main() -> int:
    try:
        if os.geteuid() != 0:
            raise Refusal("Cache preparation requires Root")
        for parent in reversed(CACHE.parents):
            trusted(parent, directory=True)
        group = grp.getgrnam("embedding-api").gr_gid
        prepare_directory(CACHE, 0, group)
        prepare_directory(CACHE / "hub", 0, group)
    except (Refusal, OSError, KeyError) as error:
        print(f"embedding-api cache: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
