"""Report a failed activation to the fixed Ops Bot endpoint."""

import http.client
import json
import os
import re
import sys


def notify(key: str, run_id: str):
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("Invalid Ops Bot key")
    if not re.fullmatch(r"[1-9][0-9]*", run_id):
        raise ValueError("Invalid GitHub run ID")
    payload = json.dumps(
        {
            "category": "fatal",
            "agent": "embedding-api",
            "title": "Embedding API activation failed",
            "body": f"Run: https://github.com/Arcanada-one/embedding-api/actions/runs/{run_id}",
            "dedup_key": f"embedding-api-deploy-{run_id}",
        }
    )
    connection = http.client.HTTPSConnection("ops.arcanada.ai", timeout=10)
    try:
        connection.request(
            "POST",
            "/events",
            body=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        if not 200 <= connection.getresponse().status < 300:
            raise RuntimeError("Ops Bot refused the failure notification")
    finally:
        connection.close()


def main() -> int:
    key = sys.stdin.readline(1024).removesuffix("\n")
    if not key:
        print("::warning::Ops Bot key is not configured for deployment failure alerts", file=sys.stderr)
        return 1
    try:
        notify(key, os.environ.get("GITHUB_RUN_ID", ""))
    except (OSError, http.client.HTTPException, ValueError, RuntimeError):
        print("::warning::Embedding API deployment failure notification failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
