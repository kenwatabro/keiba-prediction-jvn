#!/usr/bin/env python3
"""Have Claude read the weekly review and write data/reviews/<end>/introspection.md.

Runs Claude Code headless (`claude -p`) with read-only tools, so it uses the logged-in
subscription and cannot change files or run commands; this script saves its answer.
Nothing is merged, deployed or sent anywhere: the output is a proposal for a person to read.

  python3 scripts/review/introspect.py                 # newest review
  python3 scripts/review/introspect.py --end 2026-12-13
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEWS = ROOT / "data" / "reviews"
PROMPT = Path(__file__).with_name("introspection_prompt.md")
READ_ONLY_TOOLS = "Read,Grep,Glob"


def find_claude() -> str | None:
    found = shutil.which("claude")
    if found:
        return found
    nvm = Path.home() / ".nvm" / "versions" / "node"
    candidates = sorted(nvm.glob("*/bin/claude")) if nvm.exists() else []
    return str(candidates[-1]) if candidates else None


def newest_review() -> Path | None:
    dirs = sorted(p for p in REVIEWS.glob("*") if (p / "review.md").exists())
    return dirs[-1] if dirs else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end", help="Review date folder (YYYY-MM-DD). Default: newest.")
    parser.add_argument("--model", default=os.environ.get("INTROSPECTION_MODEL", ""), help="Claude model alias (default: CLI default)")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)

    review_dir = REVIEWS / args.end if args.end else newest_review()
    if not review_dir or not (review_dir / "review.md").exists():
        print("no review to introspect", file=sys.stderr)
        return 1
    claude = find_claude()
    if not claude:
        print("claude CLI not found", file=sys.stderr)
        return 1

    prompt = PROMPT.read_text(encoding="utf-8").replace("{review_dir}", str(review_dir.relative_to(ROOT)))
    cmd = [claude, "-p", "--allowedTools", READ_ONLY_TOOLS, "--disallowedTools", "Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch", "--output-format", "text"]
    if args.model:
        cmd += ["--model", args.model]
    result = subprocess.run(cmd, input=prompt, cwd=ROOT, capture_output=True, text=True, timeout=args.timeout)
    text = result.stdout.strip()
    if result.returncode != 0 or not text:
        print(f"claude failed ({result.returncode}): {result.stderr.strip()[:2000]}", file=sys.stderr)
        return 1
    out = review_dir / "introspection.md"
    out.write_text(f"# 内省メモ（〜{review_dir.name}）\n\n{text}\n", encoding="utf-8")
    print(f"introspection -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
