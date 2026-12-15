#!/usr/bin/env python3
"""Re-fetch netkeiba result pages that were saved before the full finishing table was posted.

Before the collector learned to wait for the full table, it kept the provisional page netkeiba
shows right after a race (payouts plus the first five only). This fetches result.html again for
every race of the given days whose newest saved result is incomplete, and saves it next to the
old one as result_backfill_HHMMSS.html. Pages that are still incomplete are not saved.

  python3 scripts/mini_raceday/backfill_results.py 20261212 20261213
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from netkeiba_collector import (  # noqa: E402
    RESULT_URL,
    Fetcher,
    decode_body,
    expected_runners,
    is_result_complete,
    result_row_count,
)

ROOT = Path(__file__).resolve().parents[2]


def needs_backfill(race_dir: Path) -> bool:
    pages = sorted(race_dir.glob("result_*.html"), key=lambda p: p.stat().st_mtime)
    if not pages:
        return True
    page = pages[-1].read_text(encoding="utf-8", errors="replace")
    return not is_result_complete(page, expected_runners(race_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("days", nargs="+", help="YYYYMMDD")
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "netkeiba_archive")
    parser.add_argument("--min-interval-seconds", type=float, default=3.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    fetcher = Fetcher(min_interval_seconds=args.min_interval_seconds)
    saved = still = 0
    for day in args.days:
        day_dir = args.archive / day
        race_dirs = sorted(p for p in day_dir.glob("[0-9]" * 12) if p.is_dir()) if day_dir.exists() else []
        todo = [p for p in race_dirs if needs_backfill(p)]
        print(f"{day}: {len(todo)}/{len(race_dirs)} races need a full result")
        if args.dry_run:
            continue
        for race_dir in todo:
            raw, content_type = fetcher.get(RESULT_URL.format(race_id=race_dir.name))
            page = decode_body(raw, content_type)
            if not is_result_complete(page, expected_runners(race_dir)):
                still += 1
                print(f"  {race_dir.name}: still incomplete ({result_row_count(page)} rows)")
                continue
            out = race_dir / f"result_backfill_{datetime.now().strftime('%H%M%S')}.html"
            out.write_bytes(raw)
            saved += 1
    print(f"saved {saved}, still incomplete {still}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
