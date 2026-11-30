"""Read release identity once per process, before loading model state."""

import re
from pathlib import Path


def read_release_revision(module: Path = Path(__file__), *, required: bool = False) -> str | None:
    marker = module.resolve().with_name("REVISION")
    try:
        with marker.open("rb") as source:
            content = source.read(42)
    except FileNotFoundError:
        if not required:
            return None
        raise RuntimeError("Required release REVISION is missing") from None
    if not re.fullmatch(rb"[0-9a-f]{40}\n", content):
        raise RuntimeError("Release REVISION must contain one full Git SHA")
    return content[:-1].decode("ascii")
