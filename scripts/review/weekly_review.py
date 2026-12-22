#!/usr/bin/env python3
"""Write the weekly review (review.json + review.md) to data/reviews/<end date>/.

  python3 scripts/review/weekly_review.py              # week ending yesterday
  python3 scripts/review/weekly_review.py --end 2026-12-13
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dashboard import data as D  # noqa: E402
from review.weekly import build_review, to_markdown  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from odds_freshness import week_section  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end", help="Last day of the week (YYYY-MM-DD). Default: yesterday.")
    parser.add_argument("--out-dir", type=Path, help="Default: data/reviews/<end>/")
    args = parser.parse_args(argv)

    end = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else date.today() - timedelta(days=1)
    review = build_review(end)
    out = args.out_dir or (D.DATA / "reviews" / end.isoformat())
    out.mkdir(parents=True, exist_ok=True)
    (out / "review.json").write_text(json.dumps(review.as_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    markdown = to_markdown(review)
    freshness = week_section(D.DATA / "netkeiba_archive", [d.strftime("%Y%m%d") for d in review.days])
    if freshness and "## 確率の較正" in markdown:
        markdown = markdown.replace("## 確率の較正", "\n".join(freshness) + "\n## 確率の較正", 1)
    (out / "review.md").write_text(markdown, encoding="utf-8")
    week = review.week
    print(f"review {end}: days={len(review.days)} races={week.get('races')} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
