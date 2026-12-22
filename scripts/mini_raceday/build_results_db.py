#!/usr/bin/env python3
"""Turn the saved netkeiba result pages into two CSV tables, the start of a race history that
does not depend on JRA-VAN.

  data/netkeiba_db/races.csv  one row per race: date, venue, surface, distance, going, pace call,
                              furlong splits (the leader's), first/last 3F, corner passing orders
  data/netkeiba_db/runs.csv   one row per runner: finish, time, margin, last 3F, passing positions,
                              odds, popularity, body weight

Reads only data/netkeiba_archive/ (no network). Only complete result pages count: netkeiba's
provisional page right after a race lists the first five only. Rebuilt from scratch each run;
the whole archive takes seconds.

  python3 scripts/mini_raceday/build_results_db.py
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from netkeiba.result import is_final, parse_corners, parse_laps, parse_result  # noqa: E402

JYO = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
RACE_FIELDS = ["race_id", "date", "venue", "race_num", "race_name", "surface", "distance", "direction", "weather", "going",
               "runners", "pace", "segments", "laps", "total", "first_3f", "last_3f", "corner1", "corner2", "corner3", "corner4"]
RUN_FIELDS = ["race_id", "date", "umaban", "waku", "horse_id", "horse", "jockey", "finish", "finish_text", "time", "margin",
              "last_3f", "passing", "odds", "ninki", "body_weight", "weight_diff"]


def best_result_page(race_dir: Path) -> tuple[str, list] | None:
    """The complete result page with the most rows; on a tie the one with the lap table (netkeiba
    adds it some minutes after the payouts), then the newest."""
    best, best_key = None, None
    for path in race_dir.glob("result_*.html"):
        page = path.read_text(encoding="utf-8", errors="replace")
        if not is_final(page):
            continue
        rows = parse_result(page)
        key = (len(rows), "Race_HaronTime" in page, path.stat().st_mtime)
        if best_key is None or key > best_key:
            best, best_key = (page, rows), key
    return best


def expected_runners(race_dir: Path) -> int | None:
    shutuba = sorted(race_dir.glob("shutuba_*.html"))
    if not shutuba:
        return None
    page = shutuba[-1].read_text(encoding="utf-8", errors="replace")
    return len(re.findall(r'<tr\s+class="HorseList[^"]*"\s+id="tr_\d+"', page)) or None


def race_header(page: str) -> dict[str, str]:
    name = re.search(r'<h1 class="RaceName">(.*?)</h1>', page, flags=re.DOTALL)
    data01 = re.search(r'<div class="RaceData01">(.*?)</div>', page, flags=re.DOTALL)
    raw = data01.group(1) if data01 else ""
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()
    course = re.search(r"(芝|ダ|障)\s*(\d+)m\s*([^/]*)", text)
    weather = re.search(r'aria-label="([^"]+)"', raw) or re.search(r"天候:\s*(\S+)", text)
    going = re.search(r'Item04">\s*([^<\s]+)', raw) or re.search(r"馬場:\s*(\S+)", text)
    return {
        "race_name": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", name.group(1))).strip() if name else "",
        "surface": course.group(1) if course else "",
        "distance": course.group(2) if course else "",
        "direction": (course.group(3) or "").strip() if course else "",
        "weather": weather.group(1) if weather else "",
        "going": going.group(1) if going else "",
    }


def build(archive: Path) -> tuple[list[dict], list[dict], list[str]]:
    races, runs, skipped = [], [], []
    for day_dir in sorted(p for p in archive.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name)):
        date = f"{day_dir.name[:4]}-{day_dir.name[4:6]}-{day_dir.name[6:]}"
        for race_dir in sorted(p for p in day_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d{12}", p.name)):
            found = best_result_page(race_dir)
            if not found:
                continue
            page, rows = found
            expected = expected_runners(race_dir)
            if (expected and len(rows) < expected) or (not expected and len(rows) <= 5):
                skipped.append(f"{race_dir.name} ({len(rows)} rows)")
                continue
            rid = race_dir.name
            laps = parse_laps(page)
            corners = parse_corners(page)
            race = {"race_id": rid, "date": date, "venue": JYO.get(rid[4:6], rid[4:6]), "race_num": int(rid[10:12]),
                    "runners": sum(1 for r in rows if r.rank is not None), **race_header(page)}
            if laps:
                race.update(pace=laps.pace, segments=";".join(laps.segments), laps=";".join(f"{x:.1f}" for x in laps.laps),
                            total=laps.total, first_3f=laps.split(600, last=False), last_3f=laps.split(600, last=True))
            for n in range(1, 5):
                race[f"corner{n}"] = corners.get(n, "")
            races.append(race)
            for r in rows:
                runs.append({"race_id": rid, "date": date, "umaban": r.umaban, "waku": r.waku, "horse_id": r.horse_id,
                             "horse": r.name, "jockey": r.jockey, "finish": r.rank, "finish_text": r.rank_text, "time": r.time,
                             "margin": r.margin, "last_3f": r.last3f, "passing": "-".join(map(str, r.passing)), "odds": r.odds,
                             "ninki": r.ninki, "body_weight": r.body_weight, "weight_diff": r.weight_diff})
    return races, runs, skipped


def write(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "netkeiba_archive")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "netkeiba_db")
    args = parser.parse_args(argv)
    races, runs, skipped = build(args.archive)
    write(args.out / "races.csv", RACE_FIELDS, races)
    write(args.out / "runs.csv", RUN_FIELDS, runs)
    with_laps = sum(1 for r in races if r.get("laps"))
    print(f"races {len(races)} (laps {with_laps}), runs {len(runs)}, incomplete results skipped {len(skipped)}")
    for s in skipped[:20]:
        print(f"  incomplete: {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
