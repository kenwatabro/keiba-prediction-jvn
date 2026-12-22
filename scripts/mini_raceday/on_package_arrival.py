#!/usr/bin/env python3
"""Start the race-day jobs as soon as a package for today lands in data/packages/.

The runner and the preview start from timers at 08:00 / 08:10 on Saturdays and Sundays. When
the Friday package arrives late, both have already given up for the day, and nothing ran until
someone started them by hand (12/20: package at 14:00, first prediction at 13:52 by hand).
jra-package-arrival.path watches data/packages/ and runs this:

- today must be covered by a package (race_day_runner.py --select-package-only; it also unpacks
  a new tarball). Otherwise do nothing: a package arriving on Friday is for tomorrow's timers.
- start the runner unless it is already running; it skips races that have already started.
- start the preview only if today has no preview yet, so a later file change cannot overwrite the
  morning predictions with post-start ones.

Nothing is sent anywhere.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
JST = ZoneInfo("Asia/Tokyo")


def systemctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)


def main() -> int:
    today = datetime.now(JST).date()
    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "race_day_runner.py"), "--select-package-only", "--prediction-date", today.isoformat()],
        cwd=ROOT, capture_output=True, text=True,
    )
    if check.returncode != 0:
        print(f"{today}: no package covers today; nothing to start")
        return 0
    print(check.stdout.strip().splitlines()[-1] if check.stdout.strip() else f"{today}: package found")

    if systemctl("is-active", "--quiet", "jra-raceday-runner.service").returncode == 0:
        print("runner already running")
    else:
        systemctl("reset-failed", "jra-raceday-runner.service")
        print("start runner:", systemctl("start", "--no-block", "jra-raceday-runner.service").returncode)

    stamp = today.strftime("%Y%m%d")
    preview = ROOT / "data" / "raceday" / stamp / "preview" / f"predictions_{stamp}.csv"
    if preview.exists():
        print("preview already exists")
    elif systemctl("is-active", "--quiet", "jra-ai-preview.service").returncode == 0:
        print("preview already running")
    else:
        print("start preview:", systemctl("start", "--no-block", "jra-ai-preview.service").returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
