#!/usr/bin/env python3
"""Fail unless one of the workflow runs on stdin succeeded for a commit.

The list is that of ``gh run list --json conclusion,event,headBranch,headSha``.
"""

from __future__ import annotations

import argparse
import json
import sys


def has_successful_run(
    runs: list[dict[str, object]], event: str, branch: str, sha: str
) -> bool:
    return any(
        run.get("event") == event
        and run.get("conclusion") == "success"
        and run.get("headBranch") == branch
        and run.get("headSha") == sha
        for run in runs
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True, help="what started the run")
    parser.add_argument("--branch", required=True, help="the branch or the tag")
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    runs = json.load(sys.stdin)
    if not isinstance(runs, list) or not has_successful_run(
        runs, args.event, args.branch, args.sha
    ):
        print(
            f"no successful {args.event} workflow run for {args.branch} at {args.sha}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
