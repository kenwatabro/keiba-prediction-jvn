#!/usr/bin/env python3
"""How much does the market's win log loss improve as the odds get closer to post time?

Reads the netkeiba archive (odds snapshots + result pages) and prints a markdown report.

  nice -n 10 python3 scripts/review/odds_freshness.py
  nice -n 10 python3 scripts/review/odds_freshness.py --archive /path/to/netkeiba_archive > report.md

Notes on the archive:
- odds_t1_<label>_HHMMSS.json comes from api_get_jra_odds action=init. During sales it serves a stale
  snapshot (official_datetime ~T-64) until about T-5, so on days without *_update.json files the
  m060/m030/m015/(mostly) m005 files hold the same odds.
- odds_t1_<label>_HHMMSS_update.json (from 2026-12-19) comes from action=update and is fresh.
- For each label the payload with the latest official_datetime is used (the same rule as the
  race-day runner), and its real age (post time - official_datetime) is reported.
- "final" = the win odds on the result page (what the weekly review uses); "final_json" = the
  odds_t1_final payload when its status is "result".
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from netkeiba.result import parse_result, parse_win_odds  # noqa: E402

DEFAULT_ARCHIVE = Path("/home/k/projects/keiba-prediction-jvn/data/netkeiba_archive")
LABELS = ["m060", "m030", "m015", "m005", "m002"]
OFFSETS = {"m060": 60, "m030": 30, "m015": 15, "m005": 5, "m002": 2}
SNAPS = LABELS + ["final_json", "final"]
FRESH_SLACK_MIN = 5.0  # a snapshot is "fresh" when its age <= label offset + this
ODDS_RE = re.compile(r"odds_t1_(\w+?)_(\d{6})(_update)?\.json$")
EPS = 1e-12


@dataclass
class Snapshot:
    odds: dict[int, float]
    official: datetime | None
    age_min: float | None = None  # minutes before post (negative = after post)
    source: str = ""


@dataclass
class Race:
    day: str
    race_id: str
    winner: int
    post: datetime | None
    snaps: dict[str, Snapshot] = field(default_factory=dict)
    ll: dict[str, float] = field(default_factory=dict)
    fav: dict[str, int] = field(default_factory=dict)


def _official(payload: dict) -> datetime | None:
    text = (payload.get("data") or {}).get("official_datetime")
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S") if text else None
    except ValueError:
        return None


def _positive(odds: dict[int, tuple[float | None, int | None]]) -> dict[int, float]:
    return {k: v[0] for k, v in odds.items() if v[0] is not None and v[0] > 0}


def pick_result(race_dir: Path) -> list | None:
    """Prefer result_backfill_*, else the latest result_*; return rows only if the table is complete."""
    files = sorted(race_dir.glob("result_backfill_*.html")) or sorted(race_dir.glob("result_*.html"))
    for path in reversed(files):
        rows = parse_result(path.read_text(encoding="utf-8", errors="replace"))
        if len(rows) > 5:
            return rows
    return None


def load_race(day: str, race_dir: Path) -> Race | str:
    files = list(race_dir.glob("odds_t1_*.json"))
    if not files:
        return "no_odds"
    rows = pick_result(race_dir)
    if rows is None:
        return "no_complete_result"
    winners = [r.umaban for r in rows if r.rank == 1]
    if not winners:
        return "no_winner"
    scratched = {r.umaban for r in rows if r.rank is None and r.rank_text in ("取消", "除外")}
    listed = {r.umaban for r in rows}

    by_label: dict[str, list[tuple[datetime | None, datetime, dict, str]]] = defaultdict(list)
    for path in files:
        m = ODDS_RE.match(path.name)
        if not m:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        fetched = datetime.strptime(day + m.group(2), "%Y%m%d%H%M%S")
        by_label[m.group(1)].append((_official(payload), fetched, payload, "update" if m.group(3) else "init"))

    # Post time: fetch time of the action=init file + its nominal offset (median over labels).
    posts = sorted(
        fetched + timedelta(minutes=OFFSETS[lab])
        for lab in LABELS
        for off, fetched, _, src in by_label.get(lab, [])
        if src == "init"
    )
    post = posts[len(posts) // 2] if posts else None

    race = Race(day, race_dir.name, winners[0], post)
    for lab in LABELS + ["final"]:
        cands = by_label.get(lab, [])
        if lab == "final":
            cands = [c for c in cands if c[2].get("status") == "result"]
        if not cands:
            continue
        official, _, payload, src = max(cands, key=lambda c: (c[0] or datetime.min, c[3] == "update"))
        odds = _positive(parse_win_odds(json.dumps(payload)))
        key = "final_json" if lab == "final" else lab
        race.snaps[key] = Snapshot(odds, official, source=src)

    result_odds = {r.umaban: r.odds for r in rows if r.odds and r.odds > 0}
    race.snaps["final"] = Snapshot(result_odds, None, source="result_page")

    final_known = set(race.snaps["final"].odds)
    if not final_known or not final_known <= listed:
        return "incomplete_result_odds"

    for key, snap in race.snaps.items():
        if snap.official and post:
            snap.age_min = (post - snap.official).total_seconds() / 60
        odds = {k: v for k, v in snap.odds.items() if k not in scratched}
        if race.winner not in odds:
            continue
        inv = {k: 1.0 / v for k, v in odds.items()}
        total = sum(inv.values())
        race.ll[key] = -math.log(max(inv[race.winner] / total, EPS))
        race.fav[key] = min(odds, key=lambda k: (odds[k], k))
    return race


def load_archive(archive: Path, days: set[str] | None = None) -> tuple[list[Race], dict[str, int]]:
    races: list[Race] = []
    skipped: dict[str, int] = defaultdict(int)
    for day_dir in sorted(p for p in archive.iterdir() if p.is_dir() and p.name.isdigit() and (days is None or p.name in days)):
        for race_dir in sorted(p for p in day_dir.iterdir() if p.is_dir() and len(p.name) == 12 and p.name.isdigit()):
            out = load_race(day_dir.name, race_dir)
            if isinstance(out, str):
                skipped[out] += 1
            else:
                races.append(out)
    return races, skipped


def is_fresh(race: Race, key: str) -> bool:
    if key in ("final", "final_json"):
        return True
    age = race.snaps[key].age_min if key in race.snaps else None
    return age is not None and age <= OFFSETS[key] + FRESH_SLACK_MIN


def bootstrap_ci(diffs: list[float], n: int, rng: random.Random) -> tuple[float, float]:
    if len(diffs) < 2:
        return (float("nan"), float("nan"))
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def _f(x: float | None, nd: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def ll_table(races: list[Race], keys: list[str], rng: random.Random, n_boot: int, fresh_only: bool) -> list[str]:
    lines = [
        "| snapshot | n | 実際の鮮度(中央値, 分前) | mean LL | final との差 (snap − final) | 95% CI | n(paired) |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for key in keys:
        sel = [r for r in races if key in r.ll and (not fresh_only or is_fresh(r, key))]
        if not sel:
            lines.append(f"| {key} | 0 | - | - | - | - | 0 |")
            continue
        ages = [r.snaps[key].age_min for r in sel if r.snaps[key].age_min is not None]
        age = _f(statistics.median(ages), 1) if ages else "-"
        mean = statistics.fmean(r.ll[key] for r in sel)
        paired = [r.ll[key] - r.ll["final"] for r in sel if "final" in r.ll]
        if key == "final" or not paired:
            diff, ci = "-", "-"
        else:
            lo, hi = bootstrap_ci(paired, n_boot, rng)
            diff, ci = f"{statistics.fmean(paired):+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"
        lines.append(f"| {key} | {len(sel)} | {age} | {mean:.3f} | {diff} | {ci} | {len(paired)} |")
    return lines


def fav_table(races: list[Race], fresh_only: bool) -> list[str]:
    lines = [
        "| from | n | 1番人気が final と違う | from の1番人気の勝率 | final の1番人気の勝率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ["m060", "m030", "m015", "m005", "m002"]:
        sel = [r for r in races if key in r.fav and "final" in r.fav and (not fresh_only or is_fresh(r, key))]
        if not sel:
            continue
        changed = sum(r.fav[key] != r.fav["final"] for r in sel)
        win_from = sum(r.fav[key] == r.winner for r in sel)
        win_final = sum(r.fav["final"] == r.winner for r in sel)
        n = len(sel)
        lines.append(
            f"| {key} | {n} | {changed} ({changed / n:.0%}) | {win_from / n:.0%} | {win_final / n:.0%} |"
        )
    return lines


def week_section(archive: Path, days: list[str], n_boot: int = 1000, seed: int = 0) -> list[str]:
    """Markdown for the weekly review: market LL by how long before post the odds were taken.
    Only snapshots that really were that fresh count (old init files repeat the T-60 odds)."""
    races, _ = load_archive(archive, set(days))
    if not races:
        return []
    rng = random.Random(seed)
    return [
        "### オッズの鮮度（市場LL）",
        "",
        "発走の何分前のオッズかで市場LLがどれだけ変わるか。予想は締切時点のオッズしか見られないので、"
        "最終オッズの市場LLとの差のうち、この分はモデルの責任ではない。",
        "",
        *ll_table(races, ["m030", "m015", "m005", "m002", "final"], rng, n_boot, fresh_only=True),
        "",
    ]


def build_report(archive: Path, n_boot: int, seed: int) -> str:
    rng = random.Random(seed)
    races, skipped = load_archive(archive)
    days = sorted({r.day for r in races})
    out: list[str] = [
        "# オッズの鮮度と市場ログロス",
        "",
        f"- アーカイブ: `{archive}`",
        f"- 対象: {len(races)} レース / {len(days)} 日 ({', '.join(days)})",
        f"- 除外: {dict(skipped) if skipped else 'なし'}",
        f"- LL = −log(正規化した 1/単勝オッズ の勝ち馬確率)。取消・除外とオッズなしの馬は除く。"
        f" bootstrap はレース単位 {n_boot} 回 (seed={seed})。",
        "- final = 結果ページの確定単勝オッズ（週次レビューの市場LLと同じ）。final_json = odds_t1_final（status=result のみ）。",
        "- 各ラベルは init / update のうち official_datetime が新しい方を使用。"
        f"「fresh」= 実際の鮮度が ラベル分 + {FRESH_SLACK_MIN:g} 分以内。",
        "",
    ]

    # Snapshot availability / staleness
    out += ["## スナップショットの有無と実際の鮮度", "",
            "| day | races | " + " | ".join(f"{k} (有/fresh/鮮度中央値)" for k in LABELS) + " | final_json |",
            "|---|---:|" + "---|" * (len(LABELS) + 1)]
    for day in days:
        sel = [r for r in races if r.day == day]
        cells = []
        for k in LABELS:
            have = [r for r in sel if k in r.snaps]
            fresh = sum(is_fresh(r, k) for r in have)
            ages = [r.snaps[k].age_min for r in have if r.snaps[k].age_min is not None]
            cells.append(f"{len(have)}/{fresh}/{_f(statistics.median(ages), 1) if ages else '-'}")
        fj = sum("final_json" in r.snaps for r in sel)
        out.append(f"| {day} | {len(sel)} | " + " | ".join(cells) + f" | {fj} |")
    out.append("")

    out += ["## 全レース（ラベル通り。12/19 より前は m060〜m005 が ~T-64 の古いオッズ）", ""]
    out += ll_table(races, SNAPS, rng, n_boot, fresh_only=False) + [""]
    out += ["## fresh なスナップショットだけ（実際にその時刻のオッズ）", ""]
    out += ll_table(races, SNAPS, rng, n_boot, fresh_only=True) + [""]

    upd = [r for r in races if all(is_fresh(r, k) for k in LABELS if k in r.snaps) and "m030" in r.snaps and r.snaps["m030"].source == "update"]
    if upd:
        out += [f"## 全ラベルが fresh なレースだけ（同じ {len(upd)} レースで比較）", ""]
        out += ll_table(upd, SNAPS, rng, n_boot, fresh_only=False) + [""]

    out += ["## 日別（fresh のみ, mean LL / n）", "",
            "| day | " + " | ".join(SNAPS) + " |", "|---|" + "---:|" * len(SNAPS)]
    for day in days:
        sel = [r for r in races if r.day == day]
        cells = []
        for k in SNAPS:
            v = [r.ll[k] for r in sel if k in r.ll and is_fresh(r, k)]
            cells.append(f"{statistics.fmean(v):.3f} / {len(v)}" if v else "-")
        out.append(f"| {day} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["## 1番人気の入れ替わり（fresh のみ）", ""] + fav_table(races, fresh_only=True) + [""]
    out += ["## 1番人気の入れ替わり（ラベル通り・全レース）", ""] + fav_table(races, fresh_only=False) + [""]

    # Staleness gap: what the T-20 deadline costs relative to the final-odds benchmark.
    out += ["## 締切 T-20 の「鮮度ギャップ」", ""]
    fresh_both = [r for r in races if all(k in r.ll and is_fresh(r, k) for k in ("m030", "m015")) and "final" in r.ll]
    if fresh_both:
        d30 = [r.ll["m030"] - r.ll["final"] for r in fresh_both]
        d15 = [r.ll["m015"] - r.ll["final"] for r in fresh_both]
        d20 = [(2 * a + b) / 3 for a, b in zip(d15, d30)]  # linear interpolation at T-20 (15 + (30-15)/3)
        lo, hi = bootstrap_ci(d20, n_boot, rng)
        out += [
            f"- fresh な m030 と m015 が両方あるレース: {len(fresh_both)}",
            f"- final との差: m030 {statistics.fmean(d30):+.3f}, m015 {statistics.fmean(d15):+.3f}, "
            f"T-20 補間 {statistics.fmean(d20):+.3f} (95% CI [{lo:+.3f}, {hi:+.3f}])",
            "- T-20 のオッズで予測を出すモデルを final 市場LLと比べると、この分だけ市場側が有利になっている。",
        ]
    for day_pair in (("20261212", "20261213"), ("20261219", "20261220")):
        sel = [r for r in races if r.day in day_pair and "final" in r.ll]
        if sel:
            parts = [f"final {statistics.fmean(r.ll['final'] for r in sel):.3f} (n={len(sel)})"]
            for k in LABELS:
                v = [r for r in sel if k in r.ll]
                if v:
                    ages = [r.snaps[k].age_min for r in v if r.snaps[k].age_min is not None]
                    parts.append(f"{k} {statistics.fmean(r.ll[k] for r in v):.3f} (鮮度~{_f(statistics.median(ages), 0) if ages else '-'}分)")
            out.append(f"- {day_pair[0]}–{day_pair[1][-2:]}: " + ", ".join(parts))
    out.append("")

    # Weekly reviews: model LL vs the final market, next to the market at earlier snapshots on the same days.
    reviews = archive.parent / "reviews"
    week_lines = []
    for path in sorted(reviews.glob("*/review.json")):
        try:
            review = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        week = review.get("week") or {}
        rdays = {str(d).replace("-", "") for d in review.get("days") or []}
        sel = [r for r in races if r.day in rdays and "final" in r.ll]
        if not sel or week.get("model_logloss") is None:
            continue
        model, market = week["model_logloss"], week["market_logloss"]
        cells = [path.parent.name, f"{model:.3f}", f"{market:.3f}", f"{model - market:+.3f}"]
        for k in ("m060", "m030", "m015", "m002"):
            v = [r for r in sel if k in r.ll and is_fresh(r, k)]
            if len(v) < len(sel) * 0.9:
                cells.append("-")
                continue
            d = statistics.fmean(r.ll[k] - r.ll["final"] for r in v)
            cells.append(f"{d:+.3f} → {model - (market + d):+.3f}")
        week_lines.append("| " + " | ".join(cells) + " |")
    if week_lines:
        out += [
            "## 週次レビューのギャップ分解", "",
            "各列: その時点の市場と final の差 (fresh のみ, 同じ日) → 「モデルLL − その時点の市場LL」の推定。"
            "fresh なスナップショットが 9 割未満の週は「-」。", "",
            "| week | モデルLL | 市場LL(final) | 差 | m060 | m030 | m015 | m002 |",
            "|---|---:|---:|---:|---|---|---|---|",
            *week_lines, "",
        ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args(argv)
    print(build_report(args.archive, args.bootstrap, args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
