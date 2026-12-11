"""Morning provisional predictions for every race of the day (no body weights yet, no Discord).

The race-day runner predicts each race shortly before post time, once body weights are
published. The dashboard also wants the AI's marks from the morning, so this runs the same
prediction script once for all races and writes to data/raceday/YYYYMMDD/preview/.
It exits quietly when no unpacked package covers the date.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JST = ZoneInfo("Asia/Tokyo")


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def package_covers(package_dir: Path, day: date) -> bool:
    keys = package_dir / "racekeys_weekend.txt"
    if not keys.exists():
        return False
    prefix = day.strftime("%Y%m%d")
    return any(line.startswith(prefix) for line in keys.read_text(encoding="utf-8").split())


def find_package(env_package: str | None, packages_root: Path, day: date) -> Path | None:
    if env_package and package_covers(Path(env_package), day):
        return Path(env_package)
    candidates = [p for p in packages_root.glob("*") if p.is_dir() and package_covers(p, day)]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=None, help="YYYY-MM-DD. Defaults to today (JST).")
    parser.add_argument("--env-file", default=str(PROJECT_ROOT / "data" / "env" / "race-day.env"))
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--sleep-seconds", default="1.0")
    args = parser.parse_args(argv)

    day = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else datetime.now(JST).date()
    data_root = Path(args.data_root)
    env = read_env(Path(args.env_file))
    package = find_package(env.get("JRA_VAN_PACKAGE_DIR"), data_root / "packages", day)
    if package is None:
        print(f"No unpacked package covers {day}; nothing to preview.")
        return 0

    out_dir = data_root / "raceday" / day.strftime("%Y%m%d") / "preview"
    command = [
        args.python,
        str(PROJECT_ROOT / "scripts" / "mini_raceday" / "predict_today_netkeiba_weights.py"),
        "--prediction-date", day.isoformat(),
        "--package-dir", str(package),
        "--output-dir", str(out_dir),
        "--cache-dir", str(out_dir / "cache"),
        "--sleep-seconds", str(args.sleep_seconds),
        # Read no dotenv: this job never posts to Discord.
        "--env-file", str(out_dir / "no-such.env"),
    ]
    print(f"Preview for {day} from {package.name} -> {out_dir}")
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
